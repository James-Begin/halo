"""Fused frozen-base PEFT LoRA projections using cuBLAS ``addmm_`` epilogue fusion and coalesced 4-lane Philox-7r
seed-only dropout to eliminate full-width ``lora_B`` temporaries and saved ``x_drop`` / ``act`` / ``act_drop`` buffers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.env import env_flag
from halo.kernels.fused_glu import (
    MAX_PHILOX4X_ELEMENTS,
    PHILOX4X_BLOCK,
    PHILOX4X_NUM_WARPS,
    GluCombine,
    _glu_backward_fused_lora_drop,
    _glu_forward,
    fused_glu_enabled,
)
from halo.kernels.triton_launch import cached_launch

_FUSED_LORA_ENABLED = env_flag("HALO_FUSED_LORA", True)
_ORIGINAL_PEFT_LORA_FORWARD = PeftLoraLinear.forward
# Below these element counts, launch-bound batches (e.g. seq=1024, batch=1) pay more Python Triton-dispatch overhead
# than the small x_drop buffer saves, so fall back to ATen C++ F.dropout + cuBLAS addmm_.
_PHILOX_LINEAR_MIN_ELEMENTS = 16_777_216
_PHILOX_GLU_MIN_ELEMENTS = 33_554_432


def fused_lora_enabled() -> bool:
    return _FUSED_LORA_ENABLED


def _as_2d(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


def _cast_to(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype == dtype else tensor.to(dtype)


def _scaled_mm(a: torch.Tensor, b: torch.Tensor, scaling: float) -> torch.Tensor:
    """``scaling * (a @ b)``, scaled in the GEMM's epilogue; ``beta=0`` never reads the empty output."""
    return a.new_empty((a.shape[0], b.shape[1])).addmm_(a, b, beta=0.0, alpha=scaling)


def _next_dropout_seed() -> int:
    """CPU-side deterministic seed (zero host-device sync, replayed identically by ``torch.utils.checkpoint``)."""
    return int(torch.randint(0, (1 << 31) - 1, (), dtype=torch.int64))


@triton.jit
def _philox4x_drop_lane(x_ptr, out_ptr, offs, n_elements, r, p, inv_keep):
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, tl.where(r >= p, x * inv_keep, 0.0), mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_elements", "seed"])
def _philox4x_drop_kernel(x_ptr, out_ptr, n_elements, p, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK)
    q_idx = (pid * BLOCK + tid).to(tl.int32)
    r0, r1, r2, r3 = tl.rand4x(seed, q_idx, n_rounds=7)
    base = pid * (4 * BLOCK) + tid
    _philox4x_drop_lane(x_ptr, out_ptr, base, n_elements, r0, p, inv_keep)
    _philox4x_drop_lane(x_ptr, out_ptr, base + BLOCK, n_elements, r1, p, inv_keep)
    _philox4x_drop_lane(x_ptr, out_ptr, base + 2 * BLOCK, n_elements, r2, p, inv_keep)
    _philox4x_drop_lane(x_ptr, out_ptr, base + 3 * BLOCK, n_elements, r3, p, inv_keep)


@triton.jit
def _philox4x_drop_add_lane(dst_ptr, src_ptr, offs, n_elements, r, p, inv_keep):
    mask = offs < n_elements
    dst = tl.load(dst_ptr + offs, mask=mask).to(tl.float32)
    src = tl.load(src_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dst_ptr + offs, dst + tl.where(r >= p, src * inv_keep, 0.0), mask=mask)


@cached_launch
@triton.jit(do_not_specialize=["n_elements", "seed"])
def _philox4x_drop_add_kernel(dst_ptr, src_ptr, n_elements, p, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK)
    q_idx = (pid * BLOCK + tid).to(tl.int32)
    r0, r1, r2, r3 = tl.rand4x(seed, q_idx, n_rounds=7)
    base = pid * (4 * BLOCK) + tid
    _philox4x_drop_add_lane(dst_ptr, src_ptr, base, n_elements, r0, p, inv_keep)
    _philox4x_drop_add_lane(dst_ptr, src_ptr, base + BLOCK, n_elements, r1, p, inv_keep)
    _philox4x_drop_add_lane(dst_ptr, src_ptr, base + 2 * BLOCK, n_elements, r2, p, inv_keep)
    _philox4x_drop_add_lane(dst_ptr, src_ptr, base + 3 * BLOCK, n_elements, r3, p, inv_keep)


def _philox_dropout(x: torch.Tensor, p: float, seed: int, *, inplace: bool = False) -> torch.Tensor:
    out = x if inplace else torch.empty_like(x)
    n = x.numel()
    if n > 0:
        grid = (triton.cdiv(n, 4 * PHILOX4X_BLOCK),)
        _philox4x_drop_kernel[grid](
            x, out, n, float(p), 1.0 / (1.0 - p), seed, BLOCK=PHILOX4X_BLOCK, num_warps=PHILOX4X_NUM_WARPS
        )
    return out


def _philox_dropout_add_(dst: torch.Tensor, src: torch.Tensor, p: float, seed: int) -> None:
    n = dst.numel()
    if n > 0:
        grid = (triton.cdiv(n, 4 * PHILOX4X_BLOCK),)
        _philox4x_drop_add_kernel[grid](
            dst, src, n, float(p), 1.0 / (1.0 - p), seed, BLOCK=PHILOX4X_BLOCK, num_warps=PHILOX4X_NUM_WARPS
        )


def _active_dropout_p(layer: PeftLoraLinear, adapter: str) -> float | None:
    """Return active dropout probability in ``[0, 1)``, or ``None`` if unsupported (e.g. ``p >= 1`` or custom module)."""
    dropout = layer.lora_dropout[adapter]
    if not layer.training or isinstance(dropout, nn.Identity):
        return 0.0
    if isinstance(dropout, nn.Dropout):
        p = float(dropout.p)
        return p if 0.0 <= p < 1.0 else None
    return None


class _FusedFrozenBaseLoRA(torch.autograd.Function):
    """Frozen-base LoRA linear with ``p >= 0``: fuses ``base + scaling * (drop(x) @ A.T @ B.T)`` via ``addmm_`` and
    stores only an 8-byte Philox4x-7r seed when ``p > 0`` instead of full ``x_drop`` and dropout mask buffers."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        dropout_p: float,
    ) -> torch.Tensor:
        shape = x.shape
        x2d = _as_2d(x)
        dtype = x2d.dtype
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        out = F.linear(x2d, base_w, base_b)
        if dropout_p > 0.0:
            seed = _next_dropout_seed()
            x_drop = _philox_dropout(x2d, dropout_p, seed, inplace=False)
            h = torch.mm(x_drop, a_w.t())
            del x_drop
        else:
            seed = 0
            h = torch.mm(x2d, a_w.t())
        out.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x2d, h, base_w, lora_a_w, lora_b_w)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.seed = seed
        ctx.shape = shape
        return out.view(*shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        p = ctx.dropout_p
        seed = ctx.seed
        dtype = base_w.dtype
        dy2d = _cast_to(_as_2d(grad_out), dtype)
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        dh = torch.mm(dy2d, b_w)
        d_lora_b = None
        if ctx.needs_input_grad[4]:
            d_lora_b = _cast_to(_scaled_mm(dy2d.t(), h, scaling), lora_b_w.dtype)
        d_lora_a = None
        if ctx.needs_input_grad[3]:
            if p > 0.0:
                x_drop = _philox_dropout(x2d, p, seed, inplace=False)
                d_lora_a = _cast_to(_scaled_mm(dh.t(), x_drop, scaling), lora_a_w.dtype)
                del x_drop
            else:
                d_lora_a = _cast_to(_scaled_mm(dh.t(), x2d, scaling), lora_a_w.dtype)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(dy2d, base_w)
            if p > 0.0:
                dx_lora = _scaled_mm(dh, a_w, scaling)
                _philox_dropout_add_(dx, dx_lora, p, seed)
                del dx_lora
            else:
                dx.addmm_(dh, a_w, alpha=scaling)
            dx = dx.view(ctx.shape)
        return dx, None, None, d_lora_a, d_lora_b, None, None


def _can_use_fused_lora(
    layer: PeftLoraLinear, x: torch.Tensor, kwargs: dict
) -> tuple[str, nn.Linear, nn.Linear, float] | None:
    if kwargs or not x.is_cuda or layer.disable_adapters or layer.merged or len(layer.active_adapters) != 1:
        return None
    if x.numel() > MAX_PHILOX4X_ELEMENTS:
        return None
    base = layer.base_layer
    if type(base) is not nn.Linear or base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return None
    if type(base.weight.data) is not torch.Tensor or hasattr(base, "_fsdp_state"):
        return None
    if base.bias is not None and (type(base.bias.data) is not torch.Tensor or base.bias.dtype != x.dtype):
        return None
    adapter = layer.active_adapters[0]
    if adapter not in layer.lora_A or layer.use_dora.get(adapter, False):
        return None
    dropout_p = _active_dropout_p(layer, adapter)
    if dropout_p is None:
        return None
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or type(lora_a.weight.data) is not torch.Tensor
        or type(lora_b.weight.data) is not torch.Tensor
    ):
        return None
    if (
        x.dtype != base.weight.dtype
        or lora_a.weight.dtype not in (x.dtype, torch.float32)
        or lora_b.weight.dtype not in (x.dtype, torch.float32)
    ):
        return None
    return adapter, lora_a, lora_b, dropout_p


class _FusedFrozenBaseLoRADropout(torch.autograd.Function):
    """Frozen-base LoRA linear with active ``lora_dropout`` for small launch-bound tensors: uses ATen C++ ``F.dropout``
    (zero Triton launch overhead) while fusing ``lora_B`` scaling and residual add via ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        shape = x.shape
        x2d = _as_2d(x)
        x_drop2d = _as_2d(x_drop)
        dtype = x2d.dtype
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        out = F.linear(x2d, base_w, base_b)
        h = torch.mm(x_drop2d, a_w.t())
        out.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_drop2d, h, base_w, lora_a_w, lora_b_w)
        ctx.scaling = scaling
        ctx.shape = shape
        return out.view(*shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_drop2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        dtype = base_w.dtype
        dy2d = _cast_to(_as_2d(grad_out), dtype)
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        dh = torch.mm(dy2d, b_w)
        d_lora_b = None
        if ctx.needs_input_grad[5]:
            d_lora_b = _cast_to(_scaled_mm(dy2d.t(), h, scaling), lora_b_w.dtype)
        d_lora_a = _cast_to(_scaled_mm(dh.t(), x_drop2d, scaling), lora_a_w.dtype) if ctx.needs_input_grad[4] else None
        dx_base = torch.mm(dy2d, base_w).view(ctx.shape) if ctx.needs_input_grad[0] else None
        dx_drop = _scaled_mm(dh, a_w, scaling).view(ctx.shape) if ctx.needs_input_grad[1] else None
        return dx_base, dx_drop, None, None, d_lora_a, d_lora_b, None


def fused_peft_lora_forward(self: PeftLoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if args:
        return _ORIGINAL_PEFT_LORA_FORWARD(self, x, *args, **kwargs)
    fast = _can_use_fused_lora(self, x, kwargs)
    if fast is None:
        return _ORIGINAL_PEFT_LORA_FORWARD(self, x, **kwargs)
    adapter, lora_a, lora_b, dropout_p = fast
    base = self.base_layer
    scaling = float(self.scaling[adapter])
    if dropout_p > 0.0 and x.numel() < _PHILOX_LINEAR_MIN_ELEMENTS:
        x_drop = self.lora_dropout[adapter](x)
        return _FusedFrozenBaseLoRADropout.apply(
            x, x_drop, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling
        )
    return _FusedFrozenBaseLoRA.apply(x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling, dropout_p)


class _FusedGLUDownProjLoRA(torch.autograd.Function):
    """Fused GLU + frozen-base PEFT LoRA ``down_proj`` (with optional coalesced Philox4x-7r dropout): avoids saving
    ``[N, I]`` ``act``, ``act_drop``, and dropout mask tensors by fusing dropout-masked gradient add, GLU backward, and
    in-place dropped activation recomputation into one Triton pass."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        dropout_p: float,
        combine: GluCombine,
    ) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_2d(gate), _as_2d(up)
        dtype = base_w.dtype
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        act = _glu_forward(gate2d, up2d, combine)
        out = F.linear(act, base_w, base_b)
        if dropout_p > 0.0:
            seed = _next_dropout_seed()
            _philox_dropout(act, dropout_p, seed, inplace=True)
        else:
            seed = 0
        h = torch.mm(act, a_w.t())
        del act
        out.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(gate2d, up2d, h, base_w, lora_a_w, lora_b_w)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.seed = seed
        ctx.combine = combine
        ctx.shape = shape
        return out.view(*shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate2d, up2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        p = ctx.dropout_p
        seed = ctx.seed
        combine = ctx.combine
        dtype = base_w.dtype
        dy2d = _cast_to(_as_2d(grad_out), dtype)
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        dh = torch.mm(dy2d, b_w)
        d_lora_b = None
        if ctx.needs_input_grad[5]:
            d_lora_b = _cast_to(_scaled_mm(dy2d.t(), h, scaling), lora_b_w.dtype)
        need_dgate, need_dup = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_d_lora_a = ctx.needs_input_grad[4]
        dgate = dup = d_lora_a = None
        if need_dgate or need_dup:
            d_act = torch.mm(dy2d, base_w)
            d_act_lora = None
            if p > 0.0:
                d_act_lora = _scaled_mm(dh, a_w, scaling)
            else:
                d_act.addmm_(dh, a_w, alpha=scaling)
            dgate_buf = torch.empty_like(gate2d)
            dup_buf = torch.empty_like(up2d)
            _glu_backward_fused_lora_drop(
                gate2d,
                up2d,
                d_act,
                d_act_lora,
                dgate_buf,
                dup_buf,
                combine,
                recompute_act_inplace=need_d_lora_a,
                dropout_p=p,
                dropout_seed=seed,
            )
            if d_act_lora is not None:
                del d_act_lora
            if need_d_lora_a:
                # ``_glu_backward_fused_lora_drop`` overwrote ``d_act`` in place with the recomputed dropped activation.
                d_lora_a = _cast_to(_scaled_mm(dh.t(), d_act, scaling), lora_a_w.dtype)
            del d_act
            if need_dgate:
                dgate = dgate_buf.view(ctx.shape)
            if need_dup:
                dup = dup_buf.view(ctx.shape)
        elif need_d_lora_a:
            act = _glu_forward(gate2d, up2d, combine)
            if p > 0.0:
                _philox_dropout(act, p, seed, inplace=True)
            d_lora_a = _cast_to(_scaled_mm(dh.t(), act, scaling), lora_a_w.dtype)
            del act
        return dgate, dup, None, None, d_lora_a, d_lora_b, None, None, None


class _FusedGLUDownProjDense(torch.autograd.Function):
    """Fused GLU + plain CUDA ``nn.Linear`` ``down_proj``: avoids saving the ``[N, I]`` activated tensor by
    recomputing it in place over ``d_act`` during the fused GLU backward."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        combine: GluCombine,
    ) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_2d(gate), _as_2d(up)
        act = _glu_forward(gate2d, up2d, combine)
        out = F.linear(act, weight, bias)
        del act
        ctx.save_for_backward(gate2d, up2d, weight)
        ctx.has_bias = bias is not None
        ctx.combine = combine
        ctx.shape = shape
        return out.view(*shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate2d, up2d, weight = ctx.saved_tensors
        combine = ctx.combine
        dy2d = _cast_to(_as_2d(grad_out), weight.dtype)
        d_bias = dy2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[3]) else None
        need_dgate, need_dup = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]
        dgate = dup = d_weight = None
        if need_dgate or need_dup:
            d_act = torch.mm(dy2d, weight)
            dgate_buf = torch.empty_like(gate2d)
            dup_buf = torch.empty_like(up2d)
            _glu_backward_fused_lora_drop(
                gate2d,
                up2d,
                d_act,
                None,
                dgate_buf,
                dup_buf,
                combine,
                recompute_act_inplace=need_dw,
            )
            if need_dw:
                d_weight = torch.mm(dy2d.t(), d_act)
            del d_act
            if need_dgate:
                dgate = dgate_buf.view(ctx.shape)
            if need_dup:
                dup = dup_buf.view(ctx.shape)
        elif need_dw:
            act = _glu_forward(gate2d, up2d, combine)
            d_weight = torch.mm(dy2d.t(), act)
        return dgate, dup, d_weight, d_bias, None


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


def fused_glu_down_proj(
    combine: GluCombine, gate: torch.Tensor, up: torch.Tensor, down_proj: nn.Module
) -> torch.Tensor:
    """Compute ``down_proj(combine(gate, up))`` without saving the ``[N, I]`` activated tensor when ``down_proj`` is a
    frozen-base PEFT LoRA linear or plain CUDA ``nn.Linear``."""
    if not (
        gate.is_cuda
        and up.is_cuda
        and fused_glu_enabled()
        and gate.dtype == up.dtype
        and gate.shape == up.shape
        and not _has_module_hooks(down_proj)
    ):
        return down_proj(combine(gate, up))
    if isinstance(down_proj, PeftLoraLinear) and fused_lora_enabled():
        fast = _can_use_fused_lora(down_proj, gate, {})
        if fast is not None:
            adapter, lora_a, lora_b, dropout_p = fast
            if dropout_p > 0.0 and gate.numel() < _PHILOX_GLU_MIN_ELEMENTS:
                return down_proj(combine(gate, up))
            base = down_proj.base_layer
            return _FusedGLUDownProjLoRA.apply(
                gate,
                up,
                base.weight,
                base.bias,
                lora_a.weight,
                lora_b.weight,
                float(down_proj.scaling[adapter]),
                dropout_p,
                combine,
            )
    elif (
        type(down_proj) is nn.Linear
        and type(down_proj.weight.data) is torch.Tensor
        and not hasattr(down_proj, "_fsdp_state")
        and down_proj.weight.is_cuda
        and down_proj.weight.dtype == gate.dtype
        and (
            down_proj.bias is None
            or (type(down_proj.bias.data) is torch.Tensor and down_proj.bias.dtype == gate.dtype)
        )
    ):
        return _FusedGLUDownProjDense.apply(gate, up, down_proj.weight, down_proj.bias, combine)
    return down_proj(combine(gate, up))
