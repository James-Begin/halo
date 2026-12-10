"""Fused Triton kernels for Muse Glimmer: centered `(1 + w)` Gemma-mode RMSNorm (standalone and fused with the
post-norm residual add, skipping weight-grad reductions under LoRA) and gated sigmoid multiply ``x * sigmoid(g)``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import cached_launch

_MAX_NORM_BLOCK = 16384
_SIGMOID_MUL_BLOCK = 1024
_DW_MAX_GROUPS = 256


def _norm_block_and_warps(n_cols: int) -> tuple[int, int]:
    block = triton.next_power_of_2(n_cols)
    if block <= 1024:
        return block, 4
    if block <= 4096:
        return block, 8
    return block, 16


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_res,
    stride_out,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    x_f = x.to(tl.float32)
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x_f * x_f, axis=0) / n_cols
    rstd = tl.math.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    normed = (x_f * rstd * (1.0 + w_f)).to(x.dtype)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
        out = (res.to(tl.float32) + normed.to(tl.float32)).to(res.dtype)
    else:
        out = normed
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dx,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x_f = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy_f = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    m = dy_f * (1.0 + w_f)
    coeff = tl.sum(m * x_f, axis=0) * (rstd * rstd / n_cols)
    dx = rstd * (m - x_f * coeff)
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_rows", "n_groups"])
def _centered_rms_norm_bwd_dx_dw_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    n_cols,
    n_groups,
    stride_x,
    stride_dy,
    stride_dx,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 + w_f
    acc_dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for row in range(pid, n_rows, n_groups):
        x_f = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy_f = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_norm = x_f * rstd
        acc_dw += dy_f * x_norm
        m = dy_f * scale
        coeff = tl.sum(m * x_f, axis=0) * (rstd * rstd / n_cols)
        dx = rstd * (m - x_f * coeff)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
    tl.store(partial_dw_ptr + pid * n_cols + cols, acc_dw, mask=mask)


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


def _run_centered_rms_norm_bwd(
    x2d: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor, grad_out: torch.Tensor, need_dw: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows, n_cols = x2d.shape
    dy2d = _as_2d(grad_out)
    dx2d = torch.empty((n_rows, n_cols), device=x2d.device, dtype=x2d.dtype)
    block_n, num_warps = _norm_block_and_warps(n_cols)
    if not need_dw:
        _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
            x2d,
            weight,
            dy2d,
            rstd,
            dx2d,
            n_rows,
            n_cols,
            x2d.stride(0),
            dy2d.stride(0),
            dx2d.stride(0),
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        return dx2d, None
    n_groups = min(n_rows, _DW_MAX_GROUPS)
    partial_dw = torch.empty((n_groups, n_cols), device=x2d.device, dtype=torch.float32)
    _centered_rms_norm_bwd_dx_dw_kernel[(n_groups,)](
        x2d,
        weight,
        dy2d,
        rstd,
        dx2d,
        partial_dw,
        n_rows,
        n_cols,
        n_groups,
        x2d.stride(0),
        dy2d.stride(0),
        dx2d.stride(0),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return dx2d, partial_dw.sum(dim=0).to(weight.dtype)


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        x2d = _as_2d(x)
        n_rows, n_cols = x2d.shape
        out = torch.empty((n_rows, n_cols), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n, num_warps = _norm_block_and_warps(n_cols)
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x2d,
            x2d,
            weight,
            out,
            rstd,
            n_rows,
            n_cols,
            x2d.stride(0),
            x2d.stride(0),
            out.stride(0),
            eps,
            HAS_RESIDUAL=False,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dx2d, dw = _run_centered_rms_norm_bwd(x2d, weight, rstd, grad_out, ctx.needs_input_grad[1])
        return dx2d.view(ctx.shape), dw, None


class _CenteredRMSNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        x2d, res2d = _as_2d(x), _as_2d(residual)
        n_rows, n_cols = x2d.shape
        out = torch.empty((n_rows, n_cols), device=x.device, dtype=residual.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n, num_warps = _norm_block_and_warps(n_cols)
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x2d,
            res2d,
            weight,
            out,
            rstd,
            n_rows,
            n_cols,
            x2d.stride(0),
            res2d.stride(0),
            out.stride(0),
            eps,
            HAS_RESIDUAL=True,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dx2d, dw = _run_centered_rms_norm_bwd(x2d, weight, rstd, grad_out, ctx.needs_input_grad[2])
        return dx2d.view(ctx.shape), grad_out, dw, None


def _centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).type_as(x)


def _takes_kernel(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """A CUDA row the kernel's block holds, with a plain local weight: a DTensor (tensor-parallel or still-sharded)
    weight takes the eager path, whose ops dispatch through it."""
    return x.is_cuda and x.shape[-1] <= _MAX_NORM_BLOCK and type(weight.data) is torch.Tensor


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x * rsqrt(mean(x^2) + eps) * (1 + weight)).type_as(x)`` in one fp32-accumulating Triton kernel."""
    if _takes_kernel(x, weight):
        return _CenteredRMSNorm.apply(x, weight, eps)
    return _centered_rms_norm_eager(x, weight, eps)


def centered_rms_norm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``residual + centered_rms_norm(x, weight, eps)`` in one kernel, avoiding the intermediate norm tensor."""
    if _takes_kernel(x, weight):
        return _CenteredRMSNormResidualAdd.apply(x, residual, weight, eps)
    return residual + _centered_rms_norm_eager(x, weight, eps)


@cached_launch
@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    g = tl.load(g_ptr + offsets, mask=mask).to(tl.float32)
    out = x.to(tl.float32) * tl.sigmoid(g)
    tl.store(out_ptr + offsets, out.to(x.dtype), mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_bwd_kernel(x_ptr, g_ptr, dy_ptr, dx_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x_f = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    g_f = tl.load(g_ptr + offsets, mask=mask).to(tl.float32)
    dy_f = tl.load(dy_ptr + offsets, mask=mask).to(tl.float32)
    s = tl.sigmoid(g_f)
    tl.store(dx_ptr + offsets, dy_f * s, mask=mask)
    tl.store(dg_ptr + offsets, dy_f * x_f * s * (1.0 - s), mask=mask)


class _GatedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c, g_c = x.contiguous(), gate.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n, _SIGMOID_MUL_BLOCK),)](x_c, g_c, out, n, BLOCK=_SIGMOID_MUL_BLOCK)
        ctx.save_for_backward(x_c, g_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n = x_c.numel()
        if n > 0:
            _sigmoid_mul_bwd_kernel[(triton.cdiv(n, _SIGMOID_MUL_BLOCK),)](
                x_c, g_c, dy_c, dx, dg, n, BLOCK=_SIGMOID_MUL_BLOCK
            )
        return dx, dg


def gated_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * torch.sigmoid(gate)`` in one Triton pass without saving ``sigmoid(gate)``."""
    if x.is_cuda and x.shape == gate.shape:
        return _GatedSigmoidMul.apply(x, gate)
    return x * torch.sigmoid(gate)
