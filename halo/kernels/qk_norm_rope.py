"""Per-head RMSNorm of an attention block's query and key heads followed by their rotary embedding, as one Triton
launch forward and one backward: Qwen3's ``q_norm``, ``k_norm`` and RoPE, rounded where Liger's llama-mode norm and
its RoPE kernel round, and Muse Glimmer's weightless ``qk_norm``, with or without RoPE."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import rsqrt

from halo.kernels.triton_launch import cached_launch

# Backward programs per SM: each loops over token rows and keeps its weight-gradient partial sums in registers.
_BACKWARD_PROGRAMS_PER_SM = 4


@triton.jit
def _norm_rope_heads_fwd(
    x_ptr,
    y_ptr,
    rstd_ptr,
    w_ptr,
    cos,
    sin,
    eps,
    scale,
    n_heads,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    PAD_HALF: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    half = HEAD_DIM // 2
    heads = tl.arange(0, PAD_HEADS)
    cols = tl.arange(0, PAD_HALF)
    mask = (heads[:, None] < n_heads) & (cols[None, :] < half)
    offsets = heads[:, None] * HEAD_DIM + cols[None, :]
    x1 = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + offsets + half, mask=mask, other=0.0)
    dtype = x1.dtype
    x1 = x1.to(tl.float32)
    x2 = x2.to(tl.float32)
    rstd = rsqrt((tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / HEAD_DIM + eps)
    tl.store(rstd_ptr + heads, rstd, mask=heads < n_heads)
    y1 = (x1 * rstd[:, None]).to(dtype)
    y2 = (x2 * rstd[:, None]).to(dtype)
    if HAS_WEIGHT:
        # Llama mode: the normalized row is rounded to the input dtype, then scaled by the weight and rounded again.
        w1 = tl.load(w_ptr + cols, mask=cols < half, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + half + cols, mask=cols < half, other=0.0).to(tl.float32)
        y1 = (y1 * w1[None, :]).to(dtype)
        y2 = (y2 * w2[None, :]).to(dtype)
    # The normalized head times a scale, rounded as a separate multiply rounds it; a scale of 1 changes no bit.
    y1 = (y1 * scale).to(dtype)
    y2 = (y2 * scale).to(dtype)
    if HAS_ROPE:
        tl.store(y_ptr + offsets, y1 * cos[None, :] - y2 * sin[None, :], mask=mask)
        tl.store(y_ptr + offsets + half, y2 * cos[None, :] + y1 * sin[None, :], mask=mask)
    else:
        tl.store(y_ptr + offsets, y1, mask=mask)
        tl.store(y_ptr + offsets + half, y2, mask=mask)


@cached_launch
@triton.jit
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    q_w_ptr,
    k_w_ptr,
    cos_ptr,
    sin_ptr,
    seq_len,
    cos_batch_stride,
    cos_row_stride,
    q_eps,
    k_eps,
    q_scale,
    n_q_heads,
    n_k_heads,
    HEAD_DIM: tl.constexpr,
    PAD_Q_HEADS: tl.constexpr,
    PAD_K_HEADS: tl.constexpr,
    PAD_HALF: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, PAD_HALF)
    if HAS_ROPE:
        trig = (row // seq_len) * cos_batch_stride + (row % seq_len) * cos_row_stride
        cos = tl.load(cos_ptr + trig + cols, mask=cols < HEAD_DIM // 2, other=0.0)
        sin = tl.load(sin_ptr + trig + cols, mask=cols < HEAD_DIM // 2, other=0.0)
    else:
        cos = tl.zeros((PAD_HALF,), dtype=tl.float32)
        sin = tl.zeros((PAD_HALF,), dtype=tl.float32)
    _norm_rope_heads_fwd(
        q_ptr + row * n_q_heads * HEAD_DIM,
        q_out_ptr + row * n_q_heads * HEAD_DIM,
        q_rstd_ptr + row * n_q_heads,
        q_w_ptr,
        cos,
        sin,
        q_eps,
        q_scale,
        n_q_heads,
        HEAD_DIM,
        PAD_Q_HEADS,
        PAD_HALF,
        HAS_WEIGHT,
        HAS_ROPE,
    )
    _norm_rope_heads_fwd(
        k_ptr + row * n_k_heads * HEAD_DIM,
        k_out_ptr + row * n_k_heads * HEAD_DIM,
        k_rstd_ptr + row * n_k_heads,
        k_w_ptr,
        cos,
        sin,
        k_eps,
        1.0,
        n_k_heads,
        HEAD_DIM,
        PAD_K_HEADS,
        PAD_HALF,
        HAS_WEIGHT,
        HAS_ROPE,
    )


@triton.jit
def _norm_rope_heads_bwd(
    dy_ptr,
    x_ptr,
    dx_ptr,
    rstd_ptr,
    w1,
    w2,
    cos,
    sin,
    dw1,
    dw2,
    scale,
    n_heads,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    PAD_HALF: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    half = HEAD_DIM // 2
    heads = tl.arange(0, PAD_HEADS)
    cols = tl.arange(0, PAD_HALF)
    mask = (heads[:, None] < n_heads) & (cols[None, :] < half)
    offsets = heads[:, None] * HEAD_DIM + cols[None, :]
    x1 = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    dtype = x1.dtype
    if HAS_ROPE:
        g1 = tl.load(dy_ptr + offsets, mask=mask, other=0.0).to(cos.dtype)
        g2 = tl.load(dy_ptr + offsets + half, mask=mask, other=0.0).to(cos.dtype)
        # RoPE's transpose, then the norm's backward on its output gradient, rounded as Liger's two kernels store it.
        d1 = (g1 * cos[None, :] + g2 * sin[None, :]).to(dtype)
        d2 = (g2 * cos[None, :] - g1 * sin[None, :]).to(dtype)
    else:
        d1 = tl.load(dy_ptr + offsets, mask=mask, other=0.0)
        d2 = tl.load(dy_ptr + offsets + half, mask=mask, other=0.0)
    d1 = (d1 * scale).to(dtype)
    d2 = (d2 * scale).to(dtype)
    x1 = x1.to(tl.float32)
    x2 = tl.load(x_ptr + offsets + half, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + heads, mask=heads < n_heads, other=0.0)
    if HAS_WEIGHT:
        m1 = (d1 * w1[None, :]).to(tl.float32)
        m2 = (d2 * w2[None, :]).to(tl.float32)
    else:
        m1 = d1.to(tl.float32)
        m2 = d2.to(tl.float32)
    scale = -(1 / HEAD_DIM) * (rstd * rstd * (tl.sum(m1 * x1, axis=1) + tl.sum(m2 * x2, axis=1)))
    dx1 = rstd[:, None] * m1 + rstd[:, None] * (scale[:, None] * x1)
    dx2 = rstd[:, None] * m2 + rstd[:, None] * (scale[:, None] * x2)
    tl.store(dx_ptr + offsets, dx1, mask=mask)
    tl.store(dx_ptr + offsets + half, dx2, mask=mask)
    if HAS_WEIGHT:
        dw1 += tl.sum((d1 * (x1 * rstd[:, None]).to(dtype)).to(tl.float32), axis=0)
        dw2 += tl.sum((d2 * (x2 * rstd[:, None]).to(dtype)).to(tl.float32), axis=0)
    return dw1, dw2


@cached_launch
@triton.jit
def _qk_norm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    dq_ptr,
    dk_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    q_w_ptr,
    k_w_ptr,
    cos_ptr,
    sin_ptr,
    dw_ptr,
    n_rows,
    seq_len,
    cos_batch_stride,
    cos_row_stride,
    q_scale,
    n_q_heads,
    n_k_heads,
    HEAD_DIM: tl.constexpr,
    PAD_Q_HEADS: tl.constexpr,
    PAD_K_HEADS: tl.constexpr,
    PAD_HALF: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    half = HEAD_DIM // 2
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    cols = tl.arange(0, PAD_HALF)
    cmask = cols < half
    if HAS_WEIGHT:
        qw1 = tl.load(q_w_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        qw2 = tl.load(q_w_ptr + half + cols, mask=cmask, other=0.0).to(tl.float32)
        kw1 = tl.load(k_w_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        kw2 = tl.load(k_w_ptr + half + cols, mask=cmask, other=0.0).to(tl.float32)
    else:
        qw1 = tl.zeros((PAD_HALF,), dtype=tl.float32)
        qw2 = tl.zeros((PAD_HALF,), dtype=tl.float32)
        kw1 = tl.zeros((PAD_HALF,), dtype=tl.float32)
        kw2 = tl.zeros((PAD_HALF,), dtype=tl.float32)
    dqw1 = tl.zeros((PAD_HALF,), dtype=tl.float32)
    dqw2 = tl.zeros((PAD_HALF,), dtype=tl.float32)
    dkw1 = tl.zeros((PAD_HALF,), dtype=tl.float32)
    dkw2 = tl.zeros((PAD_HALF,), dtype=tl.float32)
    for step in range(pid, n_rows, programs):
        row = step.to(tl.int64)
        if HAS_ROPE:
            trig = (row // seq_len) * cos_batch_stride + (row % seq_len) * cos_row_stride
            cos = tl.load(cos_ptr + trig + cols, mask=cmask, other=0.0)
            sin = tl.load(sin_ptr + trig + cols, mask=cmask, other=0.0)
        else:
            cos = tl.zeros((PAD_HALF,), dtype=tl.float32)
            sin = tl.zeros((PAD_HALF,), dtype=tl.float32)
        q_row = row * n_q_heads * HEAD_DIM
        k_row = row * n_k_heads * HEAD_DIM
        dqw1, dqw2 = _norm_rope_heads_bwd(
            dq_out_ptr + q_row,
            q_ptr + q_row,
            dq_ptr + q_row,
            q_rstd_ptr + row * n_q_heads,
            qw1,
            qw2,
            cos,
            sin,
            dqw1,
            dqw2,
            q_scale,
            n_q_heads,
            HEAD_DIM,
            PAD_Q_HEADS,
            PAD_HALF,
            HAS_WEIGHT,
            HAS_ROPE,
        )
        dkw1, dkw2 = _norm_rope_heads_bwd(
            dk_out_ptr + k_row,
            k_ptr + k_row,
            dk_ptr + k_row,
            k_rstd_ptr + row * n_k_heads,
            kw1,
            kw2,
            cos,
            sin,
            dkw1,
            dkw2,
            1.0,
            n_k_heads,
            HEAD_DIM,
            PAD_K_HEADS,
            PAD_HALF,
            HAS_WEIGHT,
            HAS_ROPE,
        )
    out = dw_ptr + pid * 2 * HEAD_DIM
    tl.store(out + cols, dqw1, mask=cmask)
    tl.store(out + half + cols, dqw2, mask=cmask)
    tl.store(out + HEAD_DIM + cols, dkw1, mask=cmask)
    tl.store(out + HEAD_DIM + half + cols, dkw2, mask=cmask)


@functools.cache
def _backward_programs(device_index: int) -> int:
    return _BACKWARD_PROGRAMS_PER_SM * torch.cuda.get_device_properties(device_index).multi_processor_count


def _launch_shape(q: torch.Tensor, k: torch.Tensor, q_weight: torch.Tensor | None, cos: torch.Tensor | None) -> dict:
    return {
        "HEAD_DIM": q.shape[-1],
        "PAD_Q_HEADS": triton.next_power_of_2(q.shape[2]),
        "PAD_K_HEADS": triton.next_power_of_2(k.shape[2]),
        "PAD_HALF": triton.next_power_of_2(q.shape[-1] // 2),
        "HAS_WEIGHT": q_weight is not None,
        "HAS_ROPE": cos is not None,
    }


def _trig_strides(cos: torch.Tensor | None) -> tuple[int, int]:
    """``cos``'s batch and row strides; a batch of one broadcasts over the batch."""
    if cos is None:
        return 0, 0
    return 0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1)


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, q_weight, k_weight, cos, sin, q_eps, k_eps, q_scale):
        batch, seq_len, n_q_heads, _ = q.shape
        rows = batch * seq_len
        q_out, k_out = torch.empty_like(q), torch.empty_like(k)
        q_rstd = torch.empty((rows, n_q_heads), device=q.device, dtype=torch.float32)
        k_rstd = torch.empty((rows, k.shape[2]), device=q.device, dtype=torch.float32)
        cos_batch_stride, cos_row_stride = _trig_strides(cos)
        # An absent weight or rotation is never read; ``q`` stands in for its pointer.
        _qk_norm_rope_fwd_kernel[(rows,)](
            q,
            k,
            q_out,
            k_out,
            q_rstd,
            k_rstd,
            q if q_weight is None else q_weight,
            q if k_weight is None else k_weight,
            q if cos is None else cos,
            q if sin is None else sin,
            seq_len,
            cos_batch_stride,
            cos_row_stride,
            q_eps,
            k_eps,
            q_scale,
            n_q_heads,
            k.shape[2],
            **_launch_shape(q, k, q_weight, cos),
            num_warps=4,
        )
        ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin, q_rstd, k_rstd)
        ctx.q_scale = q_scale
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out, dk_out):
        q, k, q_weight, k_weight, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
        batch, seq_len, n_q_heads, head_dim = q.shape
        rows = batch * seq_len
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        programs = min(rows, _backward_programs(q.device.index))
        dw = torch.empty((programs, 2 * head_dim), device=q.device, dtype=torch.float32)
        cos_batch_stride, cos_row_stride = _trig_strides(cos)
        _qk_norm_rope_bwd_kernel[(programs,)](
            dq_out.contiguous(),
            dk_out.contiguous(),
            q,
            k,
            dq,
            dk,
            q_rstd,
            k_rstd,
            q if q_weight is None else q_weight,
            q if k_weight is None else k_weight,
            q if cos is None else cos,
            q if sin is None else sin,
            dw,
            rows,
            seq_len,
            cos_batch_stride,
            cos_row_stride,
            ctx.q_scale,
            n_q_heads,
            k.shape[2],
            **_launch_shape(q, k, q_weight, cos),
            num_warps=4,
        )
        dq_weight = dk_weight = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            dw = dw.sum(dim=0).to(q_weight.dtype)
            dq_weight, dk_weight = dw[:head_dim], dw[head_dim:]
        return dq, dk, dq_weight, dk_weight, None, None, None, None, None


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    q_eps: float,
    k_eps: float,
    q_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm each ``[head_dim]`` head of ``q`` and ``k`` (``[batch, seq, heads, head_dim]``, contiguous) by its weight,
    then rotate it by ``cos``/``sin`` (``[1 or batch, seq, head_dim]``, the half-split convention), returning tensors
    of ``q``'s and ``k``'s shapes. One launch replaces Liger's two norms and its RoPE, saving the same tensors. Both
    weights ``None`` normalize without a scale; ``cos`` and ``sin`` ``None`` skip the rotation. ``q_scale``
    multiplies each normalized query head before its rotation."""
    if (q_weight is None) != (k_weight is None) or (cos is None) != (sin is None):
        raise ValueError("qk_norm_rope takes both norm weights or neither, and both of cos and sin or neither.")
    if cos is not None:
        cos, sin = cos.contiguous(), sin.contiguous()
    return _QKNormRope.apply(q.contiguous(), k.contiguous(), q_weight, k_weight, cos, sin, q_eps, k_eps, q_scale)
