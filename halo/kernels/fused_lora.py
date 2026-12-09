"""Fused frozen-base PEFT LoRA linear forward and backward using cuBLAS ``addmm_`` epilogue fusion to eliminate the
full-width ``lora_B`` temporary tensor, fp32 activation copies under bf16/fp16 autocast, elementwise scaling multiply,
and residual add in both directions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.env import env_flag

_FUSED_LORA_ENABLED = env_flag("HALO_FUSED_LORA", True)
_ORIGINAL_PEFT_LORA_FORWARD = PeftLoraLinear.forward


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


class _FusedFrozenBaseLoRA(torch.autograd.Function):
    """Frozen-base LoRA linear with ``dropout=0``: fuses ``base + scaling * (x @ A.T @ B.T)`` via ``addmm_`` and
    fuses ``dx_base + dx_lora`` into one ``addmm_`` in backward, supporting fp32 adapters over bf16/fp16 activations."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        shape = x.shape
        x2d = _as_2d(x)
        dtype = x2d.dtype
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        out = F.linear(x2d, base_w, base_b)
        h = torch.mm(x2d, a_w.t())
        out.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x2d, h, base_w, lora_a_w, lora_b_w)
        ctx.scaling = scaling
        ctx.shape = shape
        return out.view(*shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        dtype = base_w.dtype
        dy2d = _cast_to(_as_2d(grad_out), dtype)
        a_w = _cast_to(lora_a_w, dtype)
        b_w = _cast_to(lora_b_w, dtype)
        dh = torch.mm(dy2d, b_w)
        d_lora_b = _cast_to(_scaled_mm(dy2d.t(), h, scaling), lora_b_w.dtype) if ctx.needs_input_grad[4] else None
        d_lora_a = _cast_to(_scaled_mm(dh.t(), x2d, scaling), lora_a_w.dtype) if ctx.needs_input_grad[3] else None
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(dy2d, base_w)
            dx.addmm_(dh, a_w, alpha=scaling)
            dx = dx.view(ctx.shape)
        return dx, None, None, d_lora_a, d_lora_b, None


class _FusedFrozenBaseLoRADropout(torch.autograd.Function):
    """Frozen-base LoRA linear with active ``lora_dropout``: ``x_drop`` arrives from ``F.dropout`` so PyTorch's own
    dropout RNG and checkpoint recompute state stay intact, while ``lora_B`` scaling and add fuse into ``addmm_``."""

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
        d_lora_b = _cast_to(_scaled_mm(dy2d.t(), h, scaling), lora_b_w.dtype) if ctx.needs_input_grad[5] else None
        d_lora_a = _cast_to(_scaled_mm(dh.t(), x_drop2d, scaling), lora_a_w.dtype) if ctx.needs_input_grad[4] else None
        dx_base = torch.mm(dy2d, base_w).view(ctx.shape) if ctx.needs_input_grad[0] else None
        dx_drop = _scaled_mm(dh, a_w, scaling).view(ctx.shape) if ctx.needs_input_grad[1] else None
        return dx_base, dx_drop, None, None, d_lora_a, d_lora_b, None


def _can_use_fused_lora(
    layer: PeftLoraLinear, x: torch.Tensor, kwargs: dict
) -> tuple[str, nn.Linear, nn.Linear] | None:
    if kwargs or not x.is_cuda or layer.disable_adapters or layer.merged or len(layer.active_adapters) != 1:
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
    return adapter, lora_a, lora_b


def fused_peft_lora_forward(self: PeftLoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if args:
        return _ORIGINAL_PEFT_LORA_FORWARD(self, x, *args, **kwargs)
    fast = _can_use_fused_lora(self, x, kwargs)
    if fast is None:
        return _ORIGINAL_PEFT_LORA_FORWARD(self, x, **kwargs)
    adapter, lora_a, lora_b = fast
    base = self.base_layer
    scaling = float(self.scaling[adapter])
    dropout = self.lora_dropout[adapter]
    has_dropout = self.training and isinstance(dropout, nn.Dropout) and dropout.p > 0.0
    if has_dropout:
        x_drop = dropout(x)
        return _FusedFrozenBaseLoRADropout.apply(
            x, x_drop, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling
        )
    return _FusedFrozenBaseLoRA.apply(x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling)
