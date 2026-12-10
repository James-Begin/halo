"""transformers' ``flash_attention_3`` interface with FA3's CUDA ops called from one autograd function. Through
``flash_attn_interface`` the same kernels sit behind ``torch.library`` custom-op layers, about 0.4 ms of host time a
call, which a short row's step waits on. Calls the direct path does not cover go to transformers' own interface."""

from __future__ import annotations

import sys

import torch

from halo.models.attention.selection import flash_attention_deterministic, flash_kernel

# transformers' paged-cache inputs, which its interface sends to FA3's KV-cache kernel instead.
_PAGED_KWARGS = ("block_table", "k_cache", "v_cache")
_VARLEN_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def _stride_one_last(x: torch.Tensor | None) -> torch.Tensor | None:
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


class Fa3Attention(torch.autograd.Function):
    """``flash_attn_interface``'s ``FlashAttnFunc`` and ``FlashAttnVarlenFunc`` on the arguments transformers passes:
    the same op calls, layouts and saved tensors, so outputs and gradients are bit-identical."""

    @staticmethod
    def forward(
        ctx, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, causal, window, deterministic
    ):
        # Saved as launched, so the backward's dq, dk and dv, built like them, have a unit last stride too.
        q, k = _stride_one_last(q), _stride_one_last(k)
        v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
        out, softmax_lse, *_ = torch.ops.flash_attn_3.fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=scale,
            is_causal=causal,
            window_size_left=window[0],
            window_size_right=window[1],
            # The op's own default, 0, lets a heuristic split the keys; flash_attn_interface pins one split.
            num_splits=1,
        )
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q, ctx.max_seqlen_k = max_seqlen_q, max_seqlen_k
        ctx.scale, ctx.causal, ctx.window, ctx.deterministic = scale, causal, window, deterministic
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        torch.ops.flash_attn_3.bwd(
            *(_stride_one_last(x) for x in (dout, q, k, v, out)),
            softmax_lse,
            dq=dq,
            dk=dk,
            dv=dv,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            softmax_scale=ctx.scale,
            is_causal=ctx.causal,
            window_size_left=ctx.window[0],
            window_size_right=ctx.window[1],
            deterministic=ctx.deterministic,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


def _varlen_args(kwargs) -> tuple | None:
    """transformers' varlen inputs, when it would take its varlen call: all four given."""
    args = tuple(kwargs.get(name) for name in _VARLEN_KWARGS)
    return args if all(arg is not None for arg in args) else None


def _takes_direct_path(query, key, value, attention_mask, softcap, s_aux, kwargs) -> bool:
    """The calls transformers' FA3 path runs as one dense or varlen kernel with no cast, mask, sink, softcap, cache or
    packed-row probe; ``dropout`` is not among the conditions, as that path drops it for FA3."""
    if torch.compiler.is_compiling() or not query.is_cuda or attention_mask is not None:
        return False
    if softcap is not None or s_aux is not None or kwargs.get("output_attentions"):
        return False
    if query.dtype not in (torch.bfloat16, torch.float16) or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if query.shape[-1] != value.shape[-1] or 0 in query.shape:
        return False
    if any(kwargs.get(name) is not None for name in _PAGED_KWARGS):
        return False
    varlen = _varlen_args(kwargs)
    if varlen is not None:
        return isinstance(varlen[2], int) and isinstance(varlen[3], int)
    # A single row with position_ids is probed for packed documents with a host read, which transformers keeps.
    position_ids = kwargs.get("position_ids")
    return position_ids is None or query.shape[0] != 1 or position_ids.shape[-1] == 1


def build_fa3_attention_forward(transformers_forward):
    """``transformers_forward`` is transformers' flash interface, which takes every call the direct path leaves.
    ``ImportError`` without an FA3 build."""
    # Importing flash_attn_interface loads the extension that registers torch.ops.flash_attn_3.
    entry_points = (flash_kernel("flash_attention_3"), flash_kernel("flash_attention_3", varlen=False))
    interface = sys.modules[entry_points[0].__module__]

    def entry_points_unwrapped() -> bool:
        # A hook a profiler or test sets on flash_attn_interface's entry points sees every call, as transformers' path
        # goes through them.
        return interface.flash_attn_varlen_func is entry_points[0] and interface.flash_attn_func is entry_points[1]

    def fa3_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=None,
        sliding_window=None,
        softcap=None,
        is_causal=None,
        s_aux=None,
        **kwargs,
    ):
        if not entry_points_unwrapped() or not _takes_direct_path(
            query, key, value, attention_mask, softcap, s_aux, kwargs
        ):
            return transformers_forward(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                sliding_window=sliding_window,
                softcap=softcap,
                is_causal=is_causal,
                s_aux=s_aux,
                **kwargs,
            )
        batch, key_length = query.shape[0], key.shape[2]
        window = (-1, -1)
        if sliding_window is not None and key_length > sliding_window:
            window = (sliding_window - 1, sliding_window - 1)
        causal = is_causal if is_causal is not None else module.is_causal
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        deterministic = kwargs.get("deterministic")
        if deterministic is None:
            deterministic = flash_attention_deterministic()
        q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        varlen = _varlen_args(kwargs)
        if varlen is None:
            return Fa3Attention.apply(q, k, v, None, None, None, None, scale, causal, window, deterministic), None
        q, k, v = (x.reshape(-1, *x.shape[-2:]) for x in (q, k, v))
        out = Fa3Attention.apply(q, k, v, *varlen, scale, causal, window, deterministic)
        return out.view(batch, -1, *out.shape[-2:]), None

    fa3_attention_forward._halo_fa3_launch = True
    return fa3_attention_forward
