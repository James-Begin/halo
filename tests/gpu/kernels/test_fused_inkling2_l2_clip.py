#!/usr/bin/env python
"""Inkling 2's fused L2 clips match upstream's modules, forward and backward: the key clip, the scaled clip of the
sliding layers' queries and relative states, and the log-scaled one of the full layers', past the log scale's floor
too. Each is held to a float64 reference, and the fused error must stay within upstream's own plus rounding."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop import modeling_inkling2_loop as loop_modeling

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

DEV = "cuda"
CLASSES = (
    loop_modeling.Inkling2LoopL2Clip,
    loop_modeling.Inkling2LoopScaledL2Clip,
    loop_modeling.Inkling2LoopLogScaledL2Clip,
)
UPSTREAM = {cls: cls.forward for cls in CLASSES}
QK_THRESHOLD, REL_THRESHOLD = 22.627416997969522, 8.0
CONFIG = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=8192)
# Rows 0 and 1 start at 0 and past the log scale's floor, so the second row's factor exceeds 1.
POSITION_OFFSETS = (0, 8000)


def _inputs(heads: int, dim: int, dtype: torch.dtype, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``[2, 333, heads, dim]`` head vectors scaled per row from well under the clip to well over, one row zero."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(2, 333, heads, dim, generator=generator, device=DEV)
    x = x * torch.rand(2, 333, heads, 1, generator=generator, device=DEV) * 6 * dim**-0.5 * QK_THRESHOLD
    x[0, 5, 1] = 0.0
    positions = torch.arange(333, device=DEV) + torch.tensor(POSITION_OFFSETS, device=DEV)[:, None]
    return x.to(dtype), positions


def _reference(x, scale, threshold, positions):
    """Upstream's math in float64, without its intermediate rounding."""
    y = x.double() * (1.0 if scale is None else scale.double())
    out = y * (threshold / (y.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    if positions is not None:
        factor = 1.0 + CONFIG.log_scaling_alpha * torch.log(
            ((positions + 1).double() / CONFIG.log_scaling_n_floor).clamp(min=1.0)
        )
        out = out * factor[..., None, None]
    return out


def _run(forward, module, x, positions, probe, log_scaled):
    x = x.detach().clone().requires_grad_(True)
    args = (x,) if isinstance(module, loop_modeling.Inkling2LoopL2Clip) else (x, positions)
    out = forward(module, *args)
    (out.double() * probe).sum().backward()
    grads = [x.grad]
    scale = getattr(module, "scale", None)
    if scale is not None and scale.requires_grad:
        grads.append(scale.grad.clone())
        scale.grad = None
    return out.detach(), grads


def check(module, heads: int, dim: int, threshold: float, dtype: torch.dtype, scale_grad: bool, seed: int) -> None:
    log_scaled = isinstance(module, loop_modeling.Inkling2LoopLogScaledL2Clip)
    scale = getattr(module, "scale", None)
    if scale is not None:
        generator = torch.Generator(device=DEV).manual_seed(seed + 1)
        with torch.no_grad():
            scale.copy_(1.0 + 0.2 * torch.randn(scale.shape, generator=generator, device=DEV))
        scale.requires_grad_(scale_grad)
    x, positions = _inputs(heads, dim, dtype, seed)
    probe = torch.randn(x.shape, generator=torch.Generator(device=DEV).manual_seed(seed + 2), device=DEV).double()

    reference_x = x.detach().double().requires_grad_(True)
    reference_scale = None if scale is None else scale.detach().double().requires_grad_(scale_grad)
    reference = _reference(reference_x, reference_scale, threshold, positions if log_scaled else None)
    (reference * probe).sum().backward()
    expected = [reference_x.grad] + ([reference_scale.grad] if scale_grad and scale is not None else [])

    upstream_out, upstream_grads = _run(UPSTREAM[type(module)], module, x, positions, probe, log_scaled)
    fused_out, fused_grads = _run(type(module).forward, module, x, positions, probe, log_scaled)
    assert fused_out.dtype == upstream_out.dtype == x.dtype and fused_out.shape == upstream_out.shape
    floor = 1e-6 if dtype == torch.float32 else 8e-3
    pairs = [("out", fused_out, upstream_out, reference)] + [
        (f"grad{i}", f, u, e) for i, (f, u, e) in enumerate(zip(fused_grads, upstream_grads, expected, strict=True))
    ]
    for name, fused, upstream, exact in pairs:
        fused_err, upstream_err = max_abs_rel_err(fused, exact), max_abs_rel_err(upstream, exact)
        assert fused_err <= 1.25 * upstream_err + floor, (type(module).__name__, dtype, name, fused_err, upstream_err)


@gpu_test_main(exact_world_size=1, prefix="fused_inkling2_l2_clip", partial_state=False)
def run(ctx) -> dict:
    assert all(cls.forward is UPSTREAM[cls] for cls in CLASSES), "the patches were applied before this module loaded"
    apply_inkling2_patches()
    assert all(cls.forward is not UPSTREAM[cls] for cls in CLASSES)
    checks: dict[str, bool] = {}
    cases = (
        ("key", lambda: loop_modeling.Inkling2LoopL2Clip(QK_THRESHOLD), 8, 128, QK_THRESHOLD),
        ("query", lambda: loop_modeling.Inkling2LoopScaledL2Clip(24, 128, QK_THRESHOLD), 24, 128, QK_THRESHOLD),
        ("relative", lambda: loop_modeling.Inkling2LoopScaledL2Clip(24, 16, REL_THRESHOLD), 24, 16, REL_THRESHOLD),
        (
            "full_query",
            lambda: loop_modeling.Inkling2LoopLogScaledL2Clip(CONFIG, 24, 128, QK_THRESHOLD),
            24,
            128,
            QK_THRESHOLD,
        ),
        (
            "full_relative",
            lambda: loop_modeling.Inkling2LoopLogScaledL2Clip(CONFIG, 24, 16, REL_THRESHOLD),
            24,
            16,
            REL_THRESHOLD,
        ),
    )
    for seed, (name, build, heads, dim, threshold) in enumerate(cases):
        for dtype in (torch.bfloat16, torch.float32):
            for scale_grad in (False, True):
                if scale_grad and name == "key":
                    continue
                record_check(
                    checks,
                    f"matches_upstream[{name}-{dtype}-scale_grad={scale_grad}]",
                    lambda: check(build().to(DEV, dtype), heads, dim, threshold, dtype, scale_grad, 10 * seed),
                )
    return {"checks": checks}


if __name__ == "__main__":
    run()
