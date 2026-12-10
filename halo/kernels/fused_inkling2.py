"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini: block/message attention residuals without ``cat`` or fp32
``bmm``, coalesced ``[B, S, D]`` static/dynamic short convolutions, fused message-gate norm/mix ops, the L2 clips and a
weighted RMSNorm that writes the next op's dtype."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.triton_launch import cached_launch

_MAX_RES_H = 8192
_MIX_BLOCK_H = 512
_CONV_BLOCK_S = 32
_CONV_BLOCK_D = 128
_TANH_MIX_BLOCK = 1024
# Tile of the row-strided elementwise kernels: rows x columns.
_ROW_TILE_R = 4
_ROW_TILE_C = 256
# Rows each RMSNorm backward program walks, summing its weight gradient over them.
_NORM_BWD_ROWS = 16


def _row_block_warps(width: int) -> tuple[int, int]:
    block = triton.next_power_of_2(width)
    if block <= 1024:
        return block, 4
    if block <= 4096:
        return block, 8
    return block, 16


def _row_view(x: torch.Tensor) -> torch.Tensor:
    """``x`` as ``[rows, width]`` rows of unit stride: a view where its layout allows, as for one entry of an
    ``unbind(-2)`` of ``[..., n, width]``, else a contiguous copy."""
    rows = x.reshape(-1, x.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


# ---- 1. Fused Block / Message Attention Residual ----


@cached_launch
@triton.jit(do_not_specialize=["n_tokens", "n_blocks"])
def _attn_res_stats_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    rstd_ptr,
    scores_ptr,
    n_tokens,
    n_blocks,
    width,
    stride_blk_n,
    stride_blk_k,
    stride_part_n,
    stride_q,
    eps,
    inv_sqrt_h,
    NUM_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < width
    if k < n_blocks - 1:
        x = tl.load(blk_ptr + n * stride_blk_n + k * stride_blk_k + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(part_ptr + n * stride_part_n + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(rstd_ptr + n * n_blocks + k, rstd)
    scale = rstd * inv_sqrt_h
    base_s = (n * n_blocks + k) * NUM_Q
    for qi in tl.static_range(NUM_Q):
        qv = tl.load(q_ptr + qi * stride_q + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(scores_ptr + base_s + qi, tl.sum(x * qv, axis=0) * scale)


@cached_launch
@triton.jit(do_not_specialize=["n_tokens", "n_blocks"])
def _attn_res_mix_fwd_kernel(
    blk_ptr,
    part_ptr,
    w_ptr,
    rstd_ptr,
    out_ptr,
    n_tokens,
    n_blocks,
    width,
    stride_blk_n,
    stride_blk_k,
    stride_part_n,
    stride_out_n,
    stride_out_q,
    NUM_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    h0 = tl.program_id(1) * BLOCK_H
    cols = h0 + tl.arange(0, BLOCK_H)
    mask = cols < width
    for qi in tl.static_range(NUM_Q):
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(n_blocks - 1):
            r = tl.load(rstd_ptr + n * n_blocks + k)
            wk = tl.load(w_ptr + (n * n_blocks + k) * NUM_Q + qi) * r
            xk = tl.load(blk_ptr + n * stride_blk_n + k * stride_blk_k + cols, mask=mask, other=0.0).to(tl.float32)
            acc += wk * xk
        r_last = tl.load(rstd_ptr + n * n_blocks + (n_blocks - 1))
        w_last = tl.load(w_ptr + (n * n_blocks + (n_blocks - 1)) * NUM_Q + qi) * r_last
        x_last = tl.load(part_ptr + n * stride_part_n + cols, mask=mask, other=0.0).to(tl.float32)
        acc += w_last * x_last
        tl.store(out_ptr + n * stride_out_n + qi * stride_out_q + cols, acc, mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_tokens", "n_blocks"])
def _attn_res_bwd_stats_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    dy_ptr,
    dx_dy_ptr,
    dx_q_ptr,
    n_tokens,
    n_blocks,
    width,
    stride_blk_n,
    stride_blk_k,
    stride_part_n,
    stride_q,
    stride_dy_n,
    stride_dy_q,
    inv_sqrt_h,
    NUM_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < width
    if k < n_blocks - 1:
        x = tl.load(blk_ptr + n * stride_blk_n + k * stride_blk_k + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(part_ptr + n * stride_part_n + cols, mask=mask, other=0.0).to(tl.float32)
    base = (n * n_blocks + k) * NUM_Q
    for qi in tl.static_range(NUM_Q):
        dy = tl.load(dy_ptr + n * stride_dy_n + qi * stride_dy_q + cols, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(q_ptr + qi * stride_q + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_dy_ptr + base + qi, tl.sum(x * dy, axis=0))
        tl.store(dx_q_ptr + base + qi, tl.sum(x * qv, axis=0) * inv_sqrt_h)


@cached_launch
@triton.jit(do_not_specialize=["n_tokens", "n_blocks"])
def _attn_res_bwd_dx_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_dy_ptr,
    dx_q_ptr,
    ds_ptr,
    dblk_ptr,
    dpart_ptr,
    n_tokens,
    n_blocks,
    width,
    stride_blk_n,
    stride_blk_k,
    stride_part_n,
    stride_q,
    stride_dy_n,
    stride_dy_q,
    stride_dblk_n,
    stride_dblk_k,
    stride_dpart_n,
    inv_sqrt_h,
    NUM_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    WRITE_DS: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    h0 = tl.program_id(2) * BLOCK_H
    cols = h0 + tl.arange(0, BLOCK_H)
    mask = cols < width
    # Every program of a token derives its few softmax and norm coefficients from the [blocks, queries] dot products
    # rather than reading them from a pass of their own: ds = w * (dw - sum_k(w * dw)) with dw = rstd * <x, dy>, and
    # c = rstd^2 / width * sum_q(w * <x, dy> + ds * <x, q> / sqrt(width)).
    ks = tl.arange(0, BLOCK_K)
    qs = tl.arange(0, BLOCK_Q)
    q_mask = qs < NUM_Q
    tile = (n * n_blocks + ks[:, None]) * NUM_Q + qs[None, :]
    tile_mask = (ks[:, None] < n_blocks) & q_mask[None, :]
    r_k = tl.load(rstd_ptr + n * n_blocks + ks, mask=ks < n_blocks, other=0.0)
    w_kq = tl.load(w_ptr + tile, mask=tile_mask, other=0.0)
    dw_kq = r_k[:, None] * tl.load(dx_dy_ptr + tile, mask=tile_mask, other=0.0)
    weighted_dw = tl.sum(w_kq * dw_kq, axis=0)
    own = (n * n_blocks + k) * NUM_Q + qs
    r = tl.load(rstd_ptr + n * n_blocks + k)
    w_q = tl.load(w_ptr + own, mask=q_mask, other=0.0)
    x_dy_q = tl.load(dx_dy_ptr + own, mask=q_mask, other=0.0)
    ds_q = w_q * (r * x_dy_q - weighted_dw)
    x_q_q = tl.load(dx_q_ptr + own, mask=q_mask, other=0.0)
    ck = (r * r / width) * tl.sum(w_q * x_dy_q + ds_q * x_q_q, axis=0)
    if WRITE_DS and tl.program_id(2) == 0:
        tl.store(ds_ptr + own, ds_q, mask=q_mask)
    if k < n_blocks - 1:
        x = tl.load(blk_ptr + n * stride_blk_n + k * stride_blk_k + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(part_ptr + n * stride_part_n + cols, mask=mask, other=0.0).to(tl.float32)
    d_xhat = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for qi in tl.static_range(NUM_Q):
        wq = tl.sum(tl.where(qs == qi, w_q, 0.0), axis=0)
        dsq = tl.sum(tl.where(qs == qi, ds_q, 0.0), axis=0) * inv_sqrt_h
        dy = tl.load(dy_ptr + n * stride_dy_n + qi * stride_dy_q + cols, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(q_ptr + qi * stride_q + cols, mask=mask, other=0.0).to(tl.float32)
        d_xhat += wq * dy + dsq * qv
    dx = r * (d_xhat - ck * x)
    if k < n_blocks - 1:
        tl.store(dblk_ptr + n * stride_dblk_n + k * stride_dblk_k + cols, dx, mask=mask)
    else:
        tl.store(dpart_ptr + n * stride_dpart_n + cols, dx, mask=mask)


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_state: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        lead_shape = partial_state.shape[:-1]
        width = partial_state.shape[-1]
        n_prev = block_states.shape[-2]
        n_blocks = n_prev + 1
        num_q = queries.shape[0]
        blk = block_states.contiguous().reshape(-1, n_prev, width)
        part = partial_state.contiguous().reshape(-1, width)
        q2d = queries.contiguous().reshape(num_q, width)
        n_tokens = part.shape[0]
        inv_sqrt_h = width**-0.5

        rstd = torch.empty((n_tokens, n_blocks), device=part.device, dtype=torch.float32)
        scores = torch.empty((n_tokens, n_blocks, num_q), device=part.device, dtype=torch.float32)
        block_h, warps = _row_block_warps(width)
        _attn_res_stats_kernel[(n_tokens, n_blocks)](
            blk,
            part,
            q2d,
            rstd,
            scores,
            n_tokens,
            n_blocks,
            width,
            blk.stride(0),
            blk.stride(1),
            part.stride(0),
            q2d.stride(0),
            eps,
            inv_sqrt_h,
            NUM_Q=num_q,
            BLOCK_H=block_h,
            num_warps=warps,
        )
        weights = torch.softmax(scores, dim=1)
        out = torch.empty((n_tokens, num_q, width), device=part.device, dtype=torch.float32)
        _attn_res_mix_fwd_kernel[(n_tokens, triton.cdiv(width, _MIX_BLOCK_H))](
            blk,
            part,
            weights,
            rstd,
            out,
            n_tokens,
            n_blocks,
            width,
            blk.stride(0),
            blk.stride(1),
            part.stride(0),
            out.stride(0),
            out.stride(1),
            NUM_Q=num_q,
            BLOCK_H=_MIX_BLOCK_H,
        )
        ctx.save_for_backward(blk, part, q2d, rstd, weights)
        ctx.lead_shape = lead_shape
        ctx.blk_shape = block_states.shape
        ctx.part_shape = partial_state.shape
        ctx.q_shape = queries.shape
        return out.view(*lead_shape, num_q, width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blk, part, q2d, rstd, weights = ctx.saved_tensors
        n_tokens, n_prev, width = blk.shape
        n_blocks = n_prev + 1
        num_q = q2d.shape[0]
        inv_sqrt_h = width**-0.5
        dy = grad_out.contiguous().reshape(n_tokens, num_q, width)

        dx_dy = torch.empty((n_tokens, n_blocks, num_q), device=part.device, dtype=torch.float32)
        dx_q = torch.empty((n_tokens, n_blocks, num_q), device=part.device, dtype=torch.float32)
        block_h, warps = _row_block_warps(width)
        _attn_res_bwd_stats_kernel[(n_tokens, n_blocks)](
            blk,
            part,
            q2d,
            dy,
            dx_dy,
            dx_q,
            n_tokens,
            n_blocks,
            width,
            blk.stride(0),
            blk.stride(1),
            part.stride(0),
            q2d.stride(0),
            dy.stride(0),
            dy.stride(1),
            inv_sqrt_h,
            NUM_Q=num_q,
            BLOCK_H=block_h,
            num_warps=warps,
        )
        dblk = torch.empty_like(blk)
        dpart = torch.empty_like(part)
        write_ds = ctx.needs_input_grad[2]
        # The softmax backward's score gradient leaves the kernel only for the queries' own gradient.
        ds = torch.empty_like(dx_q) if write_ds else dx_q
        _attn_res_bwd_dx_kernel[(n_tokens, n_blocks, triton.cdiv(width, _MIX_BLOCK_H))](
            blk,
            part,
            q2d,
            dy,
            weights,
            rstd,
            dx_dy,
            dx_q,
            ds,
            dblk,
            dpart,
            n_tokens,
            n_blocks,
            width,
            blk.stride(0),
            blk.stride(1),
            part.stride(0),
            q2d.stride(0),
            dy.stride(0),
            dy.stride(1),
            dblk.stride(0),
            dblk.stride(1),
            dpart.stride(0),
            inv_sqrt_h,
            NUM_Q=num_q,
            BLOCK_H=_MIX_BLOCK_H,
            BLOCK_K=triton.next_power_of_2(n_blocks),
            BLOCK_Q=triton.next_power_of_2(num_q),
            WRITE_DS=write_ds,
        )
        dq = None
        if write_ds:
            coeff = ds * rstd.unsqueeze(-1) * inv_sqrt_h  # [N, K, Q]
            dq_f = torch.einsum("nkq,nkh->qh", coeff[:, :n_prev], blk.float()) + torch.einsum(
                "nq,nh->qh", coeff[:, n_prev], part.float()
            )
            dq = dq_f.to(q2d.dtype).view(ctx.q_shape)
        return dblk.view(ctx.blk_shape), dpart.view(ctx.part_shape), dq, None


def fused_attention_residual(
    block_states: torch.Tensor, partial_state: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor | None:
    """``[lead, Q, H]`` fp32 attention residual over ``[block_states, partial_state]``, or None when unsupported."""
    width = partial_state.shape[-1]
    if not partial_state.is_cuda or width > _MAX_RES_H or queries.shape[0] not in (1, 2, 3, 4):
        return None
    return _FusedAttentionResidual.apply(block_states, partial_state, queries, eps)


# ---- 2. Fused [B, S, D] Static Causal Short Convolution ----


@cached_launch
@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    add_ptr,
    out_ptr,
    batch_size,
    seq_len,
    hidden,
    stride_xb,
    stride_xs,
    stride_ab,
    stride_as,
    stride_ob,
    stride_os,
    stride_wd,
    inv_scale,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    num_s_blocks = tl.cdiv(seq_len, BLOCK_S)
    b = pid_bs // num_s_blocks
    s0 = (pid_bs % num_s_blocks) * BLOCK_S
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    s = s0 + tl.arange(0, BLOCK_S)
    d_mask = d < hidden
    s_mask = s < seq_len
    mask = s_mask[:, None] & d_mask[None, :]
    x_cur = tl.load(x_ptr + b * stride_xb + s[:, None] * stride_xs + d[None, :], mask=mask, other=0.0)
    acc = x_cur.to(tl.float32)
    for lag in tl.static_range(K):
        w = tl.load(w_ptr + d * stride_wd + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        src_s = s - lag
        src_mask = (src_s >= 0)[:, None] & mask
        xv = tl.load(x_ptr + b * stride_xb + src_s[:, None] * stride_xs + d[None, :], mask=src_mask, other=0.0).to(
            tl.float32
        )
        acc += xv * w[None, :]
    out = (acc * inv_scale).to(x_cur.dtype)
    if HAS_ADDEND:
        addend = tl.load(add_ptr + b * stride_ab + s[:, None] * stride_as + d[None, :], mask=mask, other=0.0)
        out = out.to(tl.float32) + addend.to(tl.float32)
    tl.store(
        out_ptr + b * stride_ob + s[:, None] * stride_os + d[None, :], out.to(out_ptr.dtype.element_ty), mask=mask
    )


@cached_launch
@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    dadd_ptr,
    batch_size,
    seq_len,
    hidden,
    stride_dyb,
    stride_dys,
    stride_dxb,
    stride_dxs,
    stride_wd,
    inv_scale,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_DADD: tl.constexpr,
):
    """The output's gradient reaches the convolution rounded to ``x``'s dtype, as upstream's cast after it rounds it;
    the addend's is the output's in the addend's dtype, written from the same load."""
    pid_bs = tl.program_id(0)
    num_s_blocks = tl.cdiv(seq_len, BLOCK_S)
    b = pid_bs // num_s_blocks
    s0 = (pid_bs % num_s_blocks) * BLOCK_S
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    s = s0 + tl.arange(0, BLOCK_S)
    d_mask = d < hidden
    s_mask = s < seq_len
    mask = s_mask[:, None] & d_mask[None, :]
    dy_cur = tl.load(dy_ptr + b * stride_dyb + s[:, None] * stride_dys + d[None, :], mask=mask, other=0.0)
    if WRITE_DADD:
        tl.store(
            dadd_ptr + b * stride_dxb + s[:, None] * stride_dxs + d[None, :],
            dy_cur.to(dadd_ptr.dtype.element_ty),
            mask=mask,
        )
    acc = dy_cur.to(dx_ptr.dtype.element_ty).to(tl.float32)
    for lag in tl.static_range(K):
        w = tl.load(w_ptr + d * stride_wd + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        dst_s = s + lag
        dst_mask = (dst_s < seq_len)[:, None] & mask
        dyv = tl.load(dy_ptr + b * stride_dyb + dst_s[:, None] * stride_dys + d[None, :], mask=dst_mask, other=0.0)
        acc += dyv.to(dx_ptr.dtype.element_ty).to(tl.float32) * w[None, :]
    dx = (acc * inv_scale).to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + b * stride_dxb + s[:, None] * stride_dxs + d[None, :], dx, mask=mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        kernel_size: int,
        addend: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        add_c = x_c if addend is None else addend.contiguous()
        batch_size, seq_len, hidden = x_c.shape
        out = torch.empty(x_c.shape, device=x.device, dtype=out_dtype)
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        grid = (batch_size * triton.cdiv(seq_len, _CONV_BLOCK_S), triton.cdiv(hidden, _CONV_BLOCK_D))
        _short_conv_fwd_kernel[grid](
            x_c,
            w_c,
            add_c,
            out,
            batch_size,
            seq_len,
            hidden,
            x_c.stride(0),
            x_c.stride(1),
            add_c.stride(0),
            add_c.stride(1),
            out.stride(0),
            out.stride(1),
            w_c.stride(0),
            inv_scale,
            K=kernel_size,
            BLOCK_S=_CONV_BLOCK_S,
            BLOCK_D=_CONV_BLOCK_D,
            HAS_ADDEND=addend is not None,
        )
        ctx.save_for_backward(x_c if weight.requires_grad else torch.empty(0, device=x.device), w_c)
        ctx.kernel_size = kernel_size
        ctx.x_dtype = x.dtype
        ctx.addend_dtype = None if addend is None else addend.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        k = ctx.kernel_size
        inv_scale = 1.0 / math.sqrt(k + 1)
        dy_c = grad_out.contiguous()
        batch_size, seq_len, hidden = dy_c.shape
        dx = torch.empty(dy_c.shape, device=dy_c.device, dtype=ctx.x_dtype)
        write_dadd = ctx.addend_dtype is not None and ctx.needs_input_grad[3]
        dadd = torch.empty(dy_c.shape, device=dy_c.device, dtype=ctx.addend_dtype) if write_dadd else dx
        grid = (batch_size * triton.cdiv(seq_len, _CONV_BLOCK_S), triton.cdiv(hidden, _CONV_BLOCK_D))
        _short_conv_bwd_dx_kernel[grid](
            dy_c,
            w_c,
            dx,
            dadd,
            batch_size,
            seq_len,
            hidden,
            dy_c.stride(0),
            dy_c.stride(1),
            dx.stride(0),
            dx.stride(1),
            w_c.stride(0),
            inv_scale,
            K=k,
            BLOCK_S=_CONV_BLOCK_S,
            BLOCK_D=_CONV_BLOCK_D,
            WRITE_DADD=write_dadd,
        )
        dw = None
        if ctx.needs_input_grad[1]:
            dy_f, x_f = dy_c.to(ctx.x_dtype).float(), x_c.float()
            dw_f = torch.empty((hidden, k), device=dy_c.device, dtype=torch.float32)
            for lag in range(k):
                if lag == 0:
                    dw_f[:, k - 1] = (dy_f * x_f).sum(dim=(0, 1)) * inv_scale
                elif lag < seq_len:
                    dw_f[:, k - 1 - lag] = (dy_f[:, lag:] * x_f[:, :-lag]).sum(dim=(0, 1)) * inv_scale
                else:
                    dw_f[:, k - 1 - lag] = 0.0
            dw = dw_f.to(w_c.dtype)
        return dx, dw, None, dadd if write_dadd else None, None


def fused_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    kernel_size: int,
    addend: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Coalesced ``[B, S, D]`` causal depthwise conv + residual + ``/ sqrt(K + 1)``, rounded to ``x``'s dtype as the
    upstream module returns it; with ``addend``, that plus ``addend`` in fp32. Written in ``out_dtype``, ``x``'s by
    default."""
    return _FusedShortConv.apply(x, weight, kernel_size, addend, out_dtype or x.dtype)


# ---- 3. Fused [B, S, D] Dynamic Short Convolution ----


@cached_launch
@triton.jit(do_not_specialize=["seq_len"])
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    sw_ptr,
    dw_ptr,
    out_ptr,
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    stride_xb,
    stride_xs,
    stride_ob,
    stride_os,
    stride_swk,
    stride_dwb,
    stride_dws,
    stride_dwh,
    inv_scale,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    num_s_blocks = tl.cdiv(seq_len, BLOCK_S)
    b = pid_bs // num_s_blocks
    s0 = (pid_bs % num_s_blocks) * BLOCK_S
    s = s0 + tl.arange(0, BLOCK_S)
    hd = tl.arange(0, BLOCK_HD)
    s_mask = s < seq_len
    hd_mask = hd < head_dim
    d = h * head_dim + hd
    mask = s_mask[:, None] & hd_mask[None, :]
    x_cur = tl.load(x_ptr + b * stride_xb + s[:, None] * stride_xs + d[None, :], mask=mask, other=0.0)
    acc = x_cur.to(tl.float32)
    for lag in tl.static_range(K):
        sw = tl.load(sw_ptr + lag * stride_swk + d, mask=hd_mask, other=0.0).to(tl.float32)
        dw = tl.load(dw_ptr + b * stride_dwb + s * stride_dws + h * stride_dwh + lag, mask=s_mask, other=0.0).to(
            tl.float32
        )
        src_s = s - lag
        src_mask = (src_s >= 0)[:, None] & mask
        xv = tl.load(x_ptr + b * stride_xb + src_s[:, None] * stride_xs + d[None, :], mask=src_mask, other=0.0).to(
            tl.float32
        )
        acc += xv * (sw[None, :] + dw[:, None])
    out = (acc * inv_scale).to(x_cur.dtype)
    tl.store(out_ptr + b * stride_ob + s[:, None] * stride_os + d[None, :], out, mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["seq_len"])
def _dyn_short_conv_bwd_kernel(
    x_ptr,
    dy_ptr,
    sw_ptr,
    dw_ptr,
    dx_ptr,
    ddw_ptr,
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    stride_xb,
    stride_xs,
    stride_dyb,
    stride_dys,
    stride_dxb,
    stride_dxs,
    stride_swk,
    stride_dwb,
    stride_dws,
    stride_dwh,
    inv_scale,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    h = tl.program_id(1)
    num_s_blocks = tl.cdiv(seq_len, BLOCK_S)
    b = pid_bs // num_s_blocks
    s0 = (pid_bs % num_s_blocks) * BLOCK_S
    s = s0 + tl.arange(0, BLOCK_S)
    hd = tl.arange(0, BLOCK_HD)
    s_mask = s < seq_len
    hd_mask = hd < head_dim
    d = h * head_dim + hd
    mask = s_mask[:, None] & hd_mask[None, :]
    dy_cur = tl.load(dy_ptr + b * stride_dyb + s[:, None] * stride_dys + d[None, :], mask=mask, other=0.0)
    dy_cur_f = dy_cur.to(tl.float32)
    acc_dx = dy_cur_f
    for lag in tl.static_range(K):
        sw = tl.load(sw_ptr + lag * stride_swk + d, mask=hd_mask, other=0.0).to(tl.float32)
        # Contribution to d_dynamic_weights[b, s, h, lag] = inv_scale * sum_hd(dy[b, s, d] * x[b, s - lag, d])
        src_s = s - lag
        src_mask = (src_s >= 0)[:, None] & mask
        xv = tl.load(x_ptr + b * stride_xb + src_s[:, None] * stride_xs + d[None, :], mask=src_mask, other=0.0).to(
            tl.float32
        )
        ddw = tl.sum(dy_cur_f * xv, axis=1) * inv_scale
        tl.store(ddw_ptr + b * stride_dwb + s * stride_dws + h * stride_dwh + lag, ddw, mask=s_mask)
        # Contribution to dx[b, s, d] from position s + lag
        dst_s = s + lag
        dst_s_ok = dst_s < seq_len
        dst_mask = dst_s_ok[:, None] & mask
        dw_dst = tl.load(
            dw_ptr + b * stride_dwb + dst_s * stride_dws + h * stride_dwh + lag, mask=dst_s_ok, other=0.0
        ).to(tl.float32)
        dy_dst = tl.load(
            dy_ptr + b * stride_dyb + dst_s[:, None] * stride_dys + d[None, :], mask=dst_mask, other=0.0
        ).to(tl.float32)
        acc_dx += dy_dst * (sw[None, :] + dw_dst[:, None])
    dx = (acc_dx * inv_scale).to(dy_cur.dtype)
    tl.store(dx_ptr + b * stride_dxb + s[:, None] * stride_dxs + d[None, :], dx, mask=mask)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, static_weight: torch.Tensor, dynamic_weights: torch.Tensor, kernel_size: int
    ) -> torch.Tensor:
        x_c = x.contiguous()
        sw_c = static_weight.contiguous()
        dw_c = dynamic_weights.contiguous()
        batch_size, seq_len, hidden = x_c.shape
        num_heads = dw_c.shape[2]
        head_dim = hidden // num_heads
        out = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)
        block_hd = triton.next_power_of_2(head_dim)
        grid = (batch_size * triton.cdiv(seq_len, _CONV_BLOCK_S), num_heads)
        _dyn_short_conv_fwd_kernel[grid](
            x_c,
            sw_c,
            dw_c,
            out,
            batch_size,
            seq_len,
            num_heads,
            head_dim,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            sw_c.stride(0),
            dw_c.stride(0),
            dw_c.stride(1),
            dw_c.stride(2),
            inv_scale,
            K=kernel_size,
            BLOCK_S=_CONV_BLOCK_S,
            BLOCK_HD=block_hd,
        )
        ctx.save_for_backward(x_c, sw_c, dw_c)
        ctx.kernel_size = kernel_size
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sw_c, dw_c = ctx.saved_tensors
        k = ctx.kernel_size
        inv_scale = 1.0 / math.sqrt(2 * k + 1)
        dy_c = grad_out.contiguous()
        batch_size, seq_len, hidden = dy_c.shape
        num_heads = dw_c.shape[2]
        head_dim = hidden // num_heads
        dx = torch.empty_like(dy_c)
        ddw = torch.empty_like(dw_c)
        block_hd = triton.next_power_of_2(head_dim)
        grid = (batch_size * triton.cdiv(seq_len, _CONV_BLOCK_S), num_heads)
        _dyn_short_conv_bwd_kernel[grid](
            x_c,
            dy_c,
            sw_c,
            dw_c,
            dx,
            ddw,
            batch_size,
            seq_len,
            num_heads,
            head_dim,
            x_c.stride(0),
            x_c.stride(1),
            dy_c.stride(0),
            dy_c.stride(1),
            dx.stride(0),
            dx.stride(1),
            sw_c.stride(0),
            dw_c.stride(0),
            dw_c.stride(1),
            dw_c.stride(2),
            inv_scale,
            K=k,
            BLOCK_S=_CONV_BLOCK_S,
            BLOCK_HD=block_hd,
        )
        dsw = None
        if ctx.needs_input_grad[1]:
            dy_f, x_f = dy_c.float(), x_c.float()
            dsw_f = torch.empty((k, hidden), device=dy_c.device, dtype=torch.float32)
            for lag in range(k):
                if lag == 0:
                    dsw_f[0] = (dy_f * x_f).sum(dim=(0, 1)) * inv_scale
                elif lag < seq_len:
                    dsw_f[lag] = (dy_f[:, lag:] * x_f[:, :-lag]).sum(dim=(0, 1)) * inv_scale
                else:
                    dsw_f[lag] = 0.0
            dsw = dsw_f.to(sw_c.dtype)
        return dx, dsw, ddw, None


def fused_dynamic_short_conv(
    x: torch.Tensor, static_weight: torch.Tensor, dynamic_weights: torch.Tensor, kernel_size: int
) -> torch.Tensor:
    """Coalesced ``[B, S, D]`` dynamic short conv + residual + ``/ sqrt(2K + 1)``; falls back to eager above head_dim 256."""
    batch_size, seq_len, hidden = x.shape
    num_heads = dynamic_weights.shape[2]
    head_dim = hidden // num_heads
    if not x.is_cuda or head_dim > 256 or hidden % num_heads != 0:
        weights = static_weight.float().T.view(num_heads, head_dim, kernel_size) + dynamic_weights.float().unsqueeze(3)
        residual = x.float()
        padded = torch.nn.functional.pad(residual.transpose(1, 2), (kernel_size - 1, 0))
        windows = padded.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, num_heads, head_dim, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(x.dtype)
    return _FusedDynamicShortConv.apply(x, static_weight, dynamic_weights, kernel_size)


# ---- 4. Fused MessageGate Primitives ----


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_cat_fwd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    n_rows,
    width,
    stride_a,
    stride_b,
    stride_out,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < width
    if half == 0:
        x = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(rstd_a_ptr + row, r)
        tl.store(out_ptr + row * stride_out + cols, x * r, mask=mask)
    else:
        x = tl.load(b_ptr + row * stride_b + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(rstd_b_ptr + row, r)
        tl.store(out_ptr + row * stride_out + width + cols, x * r, mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_cat_bwd_kernel(
    a_ptr,
    b_ptr,
    dy_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    da_ptr,
    db_ptr,
    n_rows,
    width,
    stride_a,
    stride_b,
    stride_dy,
    stride_da,
    stride_db,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < width
    if half == 0:
        x = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(rstd_a_ptr + row)
        dx = r * (dy - x * (tl.sum(dy * x, axis=0) * (r * r / width)))
        tl.store(da_ptr + row * stride_da + cols, dx, mask=mask)
    else:
        x = tl.load(b_ptr + row * stride_b + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + width + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(rstd_b_ptr + row)
        dx = r * (dy - x * (tl.sum(dy * x, axis=0) * (r * r / width)))
        tl.store(db_ptr + row * stride_db + cols, dx, mask=mask)


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        shape = a.shape
        width = shape[-1]
        a2d = _row_view(a)
        b2d = _row_view(b)
        n_rows = a2d.shape[0]
        out = torch.empty((n_rows, 2 * width), device=a.device, dtype=out_dtype)
        rstd_a = torch.empty((n_rows,), device=a.device, dtype=torch.float32)
        rstd_b = torch.empty((n_rows,), device=a.device, dtype=torch.float32)
        block_h, warps = _row_block_warps(width)
        _dual_rms_norm_cat_fwd_kernel[(n_rows, 2)](
            a2d,
            b2d,
            out,
            rstd_a,
            rstd_b,
            n_rows,
            width,
            a2d.stride(0),
            b2d.stride(0),
            out.stride(0),
            eps,
            BLOCK_H=block_h,
            num_warps=warps,
        )
        ctx.save_for_backward(a2d, b2d, rstd_a, rstd_b)
        ctx.shape = shape
        return out.view(*shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a2d, b2d, rstd_a, rstd_b = ctx.saved_tensors
        n_rows, width = a2d.shape
        dy2d = _row_view(grad_out)
        da = torch.empty(a2d.shape, device=a2d.device, dtype=a2d.dtype)
        db = torch.empty(b2d.shape, device=b2d.device, dtype=b2d.dtype)
        block_h, warps = _row_block_warps(width)
        _dual_rms_norm_cat_bwd_kernel[(n_rows, 2)](
            a2d,
            b2d,
            dy2d,
            rstd_a,
            rstd_b,
            da,
            db,
            n_rows,
            width,
            a2d.stride(0),
            b2d.stride(0),
            dy2d.stride(0),
            da.stride(0),
            db.stride(0),
            BLOCK_H=block_h,
            num_warps=warps,
        )
        return da.view(ctx.shape), db.view(ctx.shape), None, None


def fused_dual_rms_norm_cat(a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``torch.cat([rms_norm(a), rms_norm(b)], dim=-1).to(out_dtype)`` in one kernel."""
    return _DualRMSNormCat.apply(a, b, eps, out_dtype)


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _tanh_mix_fwd_kernel(
    fg_ptr,
    mg_ptr,
    h_ptr,
    m_ptr,
    out_ptr,
    n_rows,
    width,
    stride_fg,
    stride_mg,
    stride_h,
    stride_m,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)[:, None]
    cols = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
    mask = (rows < n_rows) & (cols < width)
    fg = tanh(tl.load(fg_ptr + rows * stride_fg + cols, mask=mask).to(tl.float32))
    mg = tanh(tl.load(mg_ptr + rows * stride_mg + cols, mask=mask).to(tl.float32))
    h = tl.load(h_ptr + rows * stride_h + cols, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + rows * stride_m + cols, mask=mask).to(tl.float32)
    tl.store(out_ptr + rows * width + cols, (1.0 - fg) * h + mg * m, mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _tanh_mix_bwd_kernel(
    fg_ptr,
    mg_ptr,
    h_ptr,
    m_ptr,
    dy_ptr,
    dfg_ptr,
    dmg_ptr,
    dh_ptr,
    dm_ptr,
    n_rows,
    width,
    stride_fg,
    stride_mg,
    stride_h,
    stride_m,
    stride_dy,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)[:, None]
    cols = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
    mask = (rows < n_rows) & (cols < width)
    fg = tanh(tl.load(fg_ptr + rows * stride_fg + cols, mask=mask).to(tl.float32))
    mg = tanh(tl.load(mg_ptr + rows * stride_mg + cols, mask=mask).to(tl.float32))
    h = tl.load(h_ptr + rows * stride_h + cols, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + rows * stride_m + cols, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + rows * stride_dy + cols, mask=mask).to(tl.float32)
    out = rows * width + cols
    tl.store(dfg_ptr + out, -dy * h * (1.0 - fg * fg), mask=mask)
    tl.store(dmg_ptr + out, dy * m * (1.0 - mg * mg), mask=mask)
    tl.store(dh_ptr + out, dy * (1.0 - fg), mask=mask)
    tl.store(dm_ptr + out, dy * mg, mask=mask)


def _row_tile_grid(n_rows: int, width: int) -> tuple[int, int]:
    return triton.cdiv(n_rows, _ROW_TILE_R), triton.cdiv(width, _ROW_TILE_C)


class _TanhMix(torch.autograd.Function):
    """Reads each input through its row stride, so a message unbound from ``[..., 4, hidden]`` is not copied."""

    @staticmethod
    def forward(ctx, fg: torch.Tensor, mg: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        fg2, mg2, h2, m2 = (_row_view(t) for t in (fg, mg, h, m))
        n_rows, width = h2.shape
        out = torch.empty((n_rows, width), device=h.device, dtype=torch.float32)
        if out.numel() > 0:
            _tanh_mix_fwd_kernel[_row_tile_grid(n_rows, width)](
                fg2,
                mg2,
                h2,
                m2,
                out,
                n_rows,
                width,
                fg2.stride(0),
                mg2.stride(0),
                h2.stride(0),
                m2.stride(0),
                BLOCK_R=_ROW_TILE_R,
                BLOCK_C=_ROW_TILE_C,
            )
        ctx.save_for_backward(fg2, mg2, h2, m2)
        ctx.shapes = (fg.shape, mg.shape, h.shape, m.shape)
        return out.view(h.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        fg2, mg2, h2, m2 = ctx.saved_tensors
        dy2 = _row_view(grad_out)
        n_rows, width = h2.shape
        grads = [torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in (fg2, mg2, h2, m2)]
        if dy2.numel() > 0:
            _tanh_mix_bwd_kernel[_row_tile_grid(n_rows, width)](
                fg2,
                mg2,
                h2,
                m2,
                dy2,
                *grads,
                n_rows,
                width,
                fg2.stride(0),
                mg2.stride(0),
                h2.stride(0),
                m2.stride(0),
                dy2.stride(0),
                BLOCK_R=_ROW_TILE_R,
                BLOCK_C=_ROW_TILE_C,
            )
        return tuple(grad.view(shape) for grad, shape in zip(grads, ctx.shapes, strict=True))


def fused_tanh_mix(fg: torch.Tensor, mg: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """``(1 - tanh(fg)) * h + tanh(mg) * m`` in fp32 in one Triton kernel."""
    return _TanhMix.apply(fg, mg, h, m)


@cached_launch
@triton.jit(do_not_specialize=["n_elements"])
def _gated_sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    x = tl.load(x_ptr + off, mask=mask)
    g = tl.load(g_ptr + off, mask=mask).to(tl.float32)
    tl.store(out_ptr + off, (x.to(tl.float32) * tl.sigmoid(g)).to(x.dtype), mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_elements"])
def _gated_sigmoid_mul_bwd_kernel(x_ptr, g_ptr, dy_ptr, dx_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + off, mask=mask).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(dx_ptr + off, dy * s, mask=mask)
    tl.store(dg_ptr + off, dy * x * s * (1.0 - s), mask=mask)


class _GatedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c, g_c = x.contiguous(), gate.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            _gated_sigmoid_mul_fwd_kernel[(triton.cdiv(n, _TANH_MIX_BLOCK),)](x_c, g_c, out, n, BLOCK=_TANH_MIX_BLOCK)
        ctx.save_for_backward(x_c, g_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n = dy_c.numel()
        if n > 0:
            _gated_sigmoid_mul_bwd_kernel[(triton.cdiv(n, _TANH_MIX_BLOCK),)](
                x_c, g_c, dy_c, dx, dg, n, BLOCK=_TANH_MIX_BLOCK
            )
        return dx, dg


def fused_gated_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(x.float() * sigmoid(gate.float())).to(x.dtype)`` in one Triton kernel without fp32 intermediates."""
    if x.is_cuda and x.shape == gate.shape:
        return _GatedSigmoidMul.apply(x, gate)
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


# ---- L2 clips of the query, key and relative-position states ----

# Elements per program: rows of one head vector each.
_L2_CLIP_BLOCK = 2048
_L2_CLIP_MAX_DIM = 1024


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    out_ptr,
    n_rows,
    heads,
    threshold,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    mask = row_mask[:, None] & (cols < DIM)[None, :]
    offsets = rows[:, None] * DIM + cols[None, :]
    y = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        y = y * tl.load(scale_ptr + (rows % heads)[:, None] * DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    norm = tl.sqrt_rn(tl.sum(y * y, axis=1))
    # As upstream's ``threshold / t``, which torch runs as ``t.reciprocal() * threshold``.
    factor = tl.minimum(tl.math.div_rn(tl.full(norm.shape, 1.0, tl.float32), norm + 1e-6) * threshold, 1.0)
    out = y * factor[:, None]
    if HAS_TAU:
        # Upstream rounds the clipped states to the run dtype before the log scale multiplies them.
        tau = tl.load(tau_ptr + rows // heads, mask=row_mask, other=1.0)
        out = out.to(out_ptr.dtype.element_ty).to(tl.float32) * tau[:, None]
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    dout_ptr,
    dx_ptr,
    dy_ptr,
    n_rows,
    heads,
    threshold,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    WRITE_DY: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    mask = row_mask[:, None] & (cols < DIM)[None, :]
    offsets = rows[:, None] * DIM + cols[None, :]
    y = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        scale = tl.load(scale_ptr + (rows % heads)[:, None] * DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        y = y * scale
    norm = tl.sqrt_rn(tl.sum(y * y, axis=1))
    denom = norm + 1e-6
    ratio = tl.math.div_rn(tl.full(norm.shape, 1.0, tl.float32), denom) * threshold
    g = tl.load(dout_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_TAU:
        # The gradient reaches the clip at the run dtype, as upstream's cast back between the two hands it on.
        tau = tl.load(tau_ptr + rows // heads, mask=row_mask, other=1.0)
        g = (g * tau[:, None]).to(dout_ptr.dtype.element_ty).to(tl.float32)
    # torch's clamp passes the gradient at the bound itself, and the norm's is zero at a zero vector.
    clipped = (ratio <= 1.0) & (norm > 0.0)
    coef = tl.where(clipped, -(ratio / denom) * tl.sum(y * g, axis=1) / tl.where(clipped, norm, 1.0), 0.0)
    dy = g * tl.minimum(ratio, 1.0)[:, None] + y * coef[:, None]
    if WRITE_DY:
        tl.store(dy_ptr + offsets, dy, mask=mask)
    if HAS_SCALE:
        dy = dy * scale
    tl.store(dx_ptr + offsets, dy.to(dx_ptr.dtype.element_ty), mask=mask)


def _l2_clip_launch(n_rows: int, dim: int) -> tuple[tuple[int], dict]:
    block_d = triton.next_power_of_2(dim)
    block_r = max(1, _L2_CLIP_BLOCK // block_d)
    return (triton.cdiv(n_rows, block_r),), {"DIM": dim, "BLOCK_D": block_d, "BLOCK_R": block_r, "num_warps": 4}


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor | None, tau: torch.Tensor | None, threshold: float):
        x_c = x.contiguous()
        heads, dim = x_c.shape[-2], x_c.shape[-1]
        n_rows = x_c.numel() // dim
        out = torch.empty_like(x_c)
        scale_c = None if scale is None else scale.contiguous()
        tau_c = None if tau is None else tau.float().expand(x_c.shape[:-2]).contiguous()
        if n_rows > 0:
            grid, meta = _l2_clip_launch(n_rows, dim)
            _l2_clip_fwd_kernel[grid](
                x_c,
                x_c if scale_c is None else scale_c,
                x_c if tau_c is None else tau_c,
                out,
                n_rows,
                heads,
                threshold,
                HAS_SCALE=scale_c is not None,
                HAS_TAU=tau_c is not None,
                **meta,
            )
        ctx.save_for_backward(x_c, scale_c, tau_c)
        ctx.threshold = threshold
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, scale_c, tau_c = ctx.saved_tensors
        heads, dim = x_c.shape[-2], x_c.shape[-1]
        n_rows = x_c.numel() // dim
        dout = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        scale_grad = scale_c is not None and ctx.needs_input_grad[1]
        dy = torch.empty(x_c.shape, device=x_c.device, dtype=torch.float32) if scale_grad else None
        if n_rows > 0:
            grid, meta = _l2_clip_launch(n_rows, dim)
            _l2_clip_bwd_kernel[grid](
                x_c,
                x_c if scale_c is None else scale_c,
                x_c if tau_c is None else tau_c,
                dout,
                dx,
                dx if dy is None else dy,
                n_rows,
                heads,
                ctx.threshold,
                HAS_SCALE=scale_c is not None,
                HAS_TAU=tau_c is not None,
                WRITE_DY=dy is not None,
                **meta,
            )
        dscale = None
        if scale_grad:
            dscale = (dy * x_c.float()).reshape(-1, heads, dim).sum(0).to(scale_c.dtype)
        return dx, dscale, None, None


def fused_l2_clip_applies(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dim() >= 2 and 0 < x.shape[-1] <= _L2_CLIP_MAX_DIM and x.is_floating_point()


def fused_l2_clip(
    x: torch.Tensor, scale: torch.Tensor | None, tau: torch.Tensor | None, threshold: float
) -> torch.Tensor:
    """Inkling 2's L2 clip of each ``[..., heads, dim]`` head vector in one kernel each way, in upstream's fp32 math:
    ``y = x * scale``, ``y * min(threshold / (|y| + 1e-6), 1)`` back at ``x``'s dtype and, with ``tau`` (one per
    ``x[..., 0, 0]``), that times ``tau`` and rounded again, as the log-scaled clip does."""
    return _FusedL2Clip.apply(x, scale, tau, float(threshold))


# ---- Weighted RMSNorm written in the dtype of the op it feeds ----


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(x_ptr, w_ptr, out_ptr, rstd_ptr, n_rows, width, stride_x, eps, BLOCK_H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(rstd_ptr + row, r)
    tl.store(out_ptr + row * width + cols, (x * r * w).to(out_ptr.dtype.element_ty), mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_ptr,
    n_rows,
    width,
    stride_x,
    stride_dy,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DW: tl.constexpr,
):
    """``ROWS`` rows per program; with ``HAS_DW`` each program writes its rows' weight-gradient sum to its own row of
    ``dw_ptr``."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < width
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in tl.static_range(ROWS):
        row = (pid * ROWS + i).to(tl.int64)
        row_mask = mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=row_mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=row_mask, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row, mask=row < n_rows, other=0.0)
        x_hat = x * r
        g = dy * w
        dx = r * (g - x_hat * (tl.sum(g * x_hat, axis=0) / width))
        tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=row_mask)
        if HAS_DW:
            dw += dy * x_hat
    if HAS_DW:
        tl.store(dw_ptr + pid * width + cols, dw, mask=mask)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        x2d = _row_view(x)
        n_rows, width = x2d.shape
        out = torch.empty((n_rows, width), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_h, warps = _row_block_warps(width)
        if n_rows > 0:
            _rms_norm_fwd_kernel[(n_rows,)](
                x2d, weight, out, rstd, n_rows, width, x2d.stride(0), eps, BLOCK_H=block_h, num_warps=warps
            )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.x_shape = x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        n_rows, width = x2d.shape
        dy2d = _row_view(grad_out)
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        has_dw = ctx.needs_input_grad[1]
        programs = triton.cdiv(n_rows, _NORM_BWD_ROWS)
        dw_rows = torch.zeros((max(programs, 1), width), device=x2d.device, dtype=torch.float32) if has_dw else rstd
        block_h, warps = _row_block_warps(width)
        if n_rows > 0:
            _rms_norm_bwd_kernel[(programs,)](
                x2d,
                weight,
                dy2d,
                rstd,
                dx,
                dw_rows,
                n_rows,
                width,
                x2d.stride(0),
                dy2d.stride(0),
                ROWS=_NORM_BWD_ROWS,
                BLOCK_H=block_h,
                HAS_DW=has_dw,
                num_warps=warps,
            )
        dw = dw_rows.sum(0).to(weight.dtype) if has_dw else None
        return dx.view(ctx.x_shape), dw, None, None


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``rms_norm(x.float(), weight.float(), eps).to(out_dtype)`` in one kernel each way, the statistics and the weight
    multiply in fp32; the gradient of ``x`` comes back in ``x``'s dtype and the weight's in the weight's."""
    return _RMSNorm.apply(x, weight, eps, out_dtype)
