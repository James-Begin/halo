#!/usr/bin/env python
"""Fused frozen-base LoRA projections match a float64 reference, forward and backward, on each path the dispatch
takes: no dropout, ATen dropout below the Philox floor, Philox dropout at it, and the fused GLU ``down_proj``. The
scalings are the reference rows' 2.0 and 0.75, which no power of two reaches, so a scale applied twice or dropped in
any gradient shows."""

from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.kernels import fused_lora
from halo.kernels.fused_glu import GluCombine, silu_mul_eager
from halo.kernels.fused_lora import fused_glu_down_proj, fused_peft_lora_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

IN_FEATURES, OUT_FEATURES, INTERMEDIATE, RANK = 1024, 768, 2048, 16
DROPOUT_P = 0.1
# alpha / r = 2.0 and 0.75.
LORA_ALPHAS = (32, 12)
SMALL_ROWS = 1000
PHILOX_LINEAR_ROWS = fused_lora._PHILOX_LINEAR_MIN_ELEMENTS // IN_FEATURES
PHILOX_GLU_ROWS = fused_lora._PHILOX_GLU_MIN_ELEMENTS // INTERMEDIATE
# bf16 operands against float64; a scaling error moves a LoRA gradient by 25% or more.
TOLERANCE = 2e-2


class _Projection(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _lora_layer(in_features: int, lora_alpha: int, dropout_p: float) -> nn.Module:
    """A bf16 frozen base under fp32 adapters, as PEFT casts them, with ``lora_B`` drawn non-zero so the adapter
    carries a gradient through every operand."""
    model = _Projection(in_features, OUT_FEATURES).to("cuda", torch.bfloat16)
    config = LoraConfig(r=RANK, lora_alpha=lora_alpha, lora_dropout=dropout_p, target_modules=["proj"])
    layer = get_peft_model(model, config).base_model.model.proj
    generator = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for weight, fan_in in (
            (layer.base_layer.weight, in_features),
            (layer.base_layer.bias, in_features),
            (layer.lora_A["default"].weight, in_features),
            (layer.lora_B["default"].weight, RANK),
        ):
            weight.copy_(torch.randn(weight.shape, generator=generator, device="cuda") * fan_in**-0.5)
    layer.train()
    assert layer.lora_A["default"].weight.dtype == torch.float32
    return layer


def _random_rows(n_rows: int, width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(n_rows, width, generator=generator, device="cuda", dtype=torch.bfloat16)


def _philox_mask(shape: torch.Size, seed_key: int) -> torch.Tensor:
    """The keep mask, scaled by ``1 / (1 - p)``, that the first fused call after ``torch.manual_seed(seed_key)``
    draws."""
    torch.manual_seed(seed_key)
    seed = fused_lora._next_dropout_seed()
    ones = torch.ones(shape, device="cuda")
    return fused_lora._philox_dropout(ones, DROPOUT_P, seed).double()


def _adapter_grads(layer: nn.Module) -> list[torch.Tensor]:
    return [layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad]


def _reference_lora(
    layer: nn.Module, x: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``base(x) + scaling * B(A(mask * x))`` over a float64 ``x``, with the float64 leaves standing in for ``A``
    and ``B``."""
    lora_a = layer.lora_A["default"].weight.detach().double().requires_grad_(True)
    lora_b = layer.lora_B["default"].weight.detach().double().requires_grad_(True)
    dropped = x if mask is None else x * mask
    base = F.linear(x, layer.base_layer.weight.double(), layer.base_layer.bias.double())
    return base + layer.scaling["default"] * F.linear(F.linear(dropped, lora_a), lora_b), lora_a, lora_b


def _compare(label: str, fused: list[torch.Tensor], reference: list[torch.Tensor]) -> None:
    pairs = zip(fused, reference, strict=True)
    errors = [max_abs_rel_err(actual.detach(), expected.detach()) for actual, expected in pairs]
    assert all(error < TOLERANCE for error in errors), f"{label}: rel error per tensor {errors}"


def test_lora_linear_matches_reference(lora_alpha: int, dropout_p: float, n_rows: int, function) -> None:
    layer = _lora_layer(IN_FEATURES, lora_alpha, dropout_p)
    x = _random_rows(n_rows, IN_FEATURES, seed=n_rows).requires_grad_(True)
    grad = _random_rows(n_rows, OUT_FEATURES, seed=n_rows + 1)
    mask = None
    if function is fused_lora._FusedFrozenBaseLoRADropout:
        rng_state = torch.cuda.get_rng_state()
        mask = (layer.lora_dropout["default"](x.detach()) != 0).double() / (1 - dropout_p)
        torch.cuda.set_rng_state(rng_state)
    elif dropout_p > 0.0:
        mask = _philox_mask(x.shape, seed_key=n_rows)
        torch.manual_seed(n_rows)
    with patch.object(function, "apply", wraps=function.apply) as spy:
        out = fused_peft_lora_forward(layer, x)
    assert spy.call_count == 1, f"{function.__name__} took {spy.call_count} calls, expected 1"
    out.backward(grad)
    x64 = x.detach().double().requires_grad_(True)
    expected, lora_a, lora_b = _reference_lora(layer, x64, mask)
    expected.backward(grad.double())
    _compare(
        f"alpha={lora_alpha} p={dropout_p} rows={n_rows}",
        [out, x.grad, *_adapter_grads(layer)],
        [expected, x64.grad, lora_a.grad, lora_b.grad],
    )


def test_glu_down_proj_lora_matches_reference(lora_alpha: int, dropout_p: float, n_rows: int) -> None:
    layer = _lora_layer(INTERMEDIATE, lora_alpha, dropout_p)
    gate = _random_rows(n_rows, INTERMEDIATE, seed=n_rows).requires_grad_(True)
    up = _random_rows(n_rows, INTERMEDIATE, seed=n_rows + 1).requires_grad_(True)
    grad = _random_rows(n_rows, OUT_FEATURES, seed=n_rows + 2)
    mask = None
    if dropout_p > 0.0:
        mask = _philox_mask(gate.shape, seed_key=n_rows)
        torch.manual_seed(n_rows)
    function = fused_lora._FusedGLUDownProjLoRA
    with patch.object(function, "apply", wraps=function.apply) as spy:
        out = fused_glu_down_proj(GluCombine.silu(), gate, up, layer)
    assert spy.call_count == 1, f"{function.__name__} took {spy.call_count} calls, expected 1"
    out.backward(grad)
    gate64 = gate.detach().double().requires_grad_(True)
    up64 = up.detach().double().requires_grad_(True)
    expected, lora_a, lora_b = _reference_lora(layer, silu_mul_eager(gate64, up64), mask)
    expected.backward(grad.double())
    _compare(
        f"glu alpha={lora_alpha} p={dropout_p} rows={n_rows}",
        [out, gate.grad, up.grad, *_adapter_grads(layer)],
        [expected, gate64.grad, up64.grad, lora_a.grad, lora_b.grad],
    )


@gpu_test_main(exact_world_size=1, prefix="fused_lora", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    linear_paths = (
        (0.0, SMALL_ROWS, fused_lora._FusedFrozenBaseLoRA),
        (DROPOUT_P, SMALL_ROWS, fused_lora._FusedFrozenBaseLoRADropout),
        (DROPOUT_P, PHILOX_LINEAR_ROWS, fused_lora._FusedFrozenBaseLoRA),
    )
    for lora_alpha in LORA_ALPHAS:
        for dropout_p, n_rows, function in linear_paths:
            record_check(
                checks,
                f"lora_linear_matches_reference[alpha={lora_alpha},p={dropout_p},rows={n_rows}]",
                lambda: test_lora_linear_matches_reference(lora_alpha, dropout_p, n_rows, function),
            )
        for dropout_p, n_rows in ((0.0, SMALL_ROWS), (DROPOUT_P, PHILOX_GLU_ROWS)):
            record_check(
                checks,
                f"glu_down_proj_lora_matches_reference[alpha={lora_alpha},p={dropout_p},rows={n_rows}]",
                lambda: test_glu_down_proj_lora_matches_reference(lora_alpha, dropout_p, n_rows),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
