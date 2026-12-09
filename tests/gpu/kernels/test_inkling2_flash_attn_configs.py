#!/usr/bin/env python
"""Inkling 2's attention kernels give the same bits under every config their autotuner may pick, forward and backward,
sliding and full, so the config a launch's timing picks never moves its loss."""

import torch

import halo.kernels.inkling2_flash_attn as flash_attn
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
# Inkling-2-Mini's heads, at a length that leaves a partial tile and spans the window and the relative extent.
HEADS, KV_HEADS, HEAD_DIM = 24, 8, 128
LENGTH, REL_EXTENT, WINDOW = 300, 96, 64
KERNELS = {
    "fwd": flash_attn._fwd_kernel,
    "dq": flash_attn._bwd_dq_dpb_kernel,
    "dkdv": flash_attn._bwd_dkdv_kernel,
}
OUTPUTS = ("out", "dq", "dk", "dv", "d_position_bias", "d_sinks")


def _attention(window: int | None) -> list[torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(LENGTH if window is None else window)

    def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, device=DEV, generator=generator) * scale).to(torch.bfloat16)

    query = randn(1, LENGTH, HEADS, HEAD_DIM).transpose(1, 2).requires_grad_(True)
    key = randn(1, LENGTH, KV_HEADS, HEAD_DIM).transpose(1, 2).requires_grad_(True)
    value = randn(1, LENGTH, KV_HEADS, HEAD_DIM).transpose(1, 2).requires_grad_(True)
    position_bias = randn(1, LENGTH, HEADS, REL_EXTENT, scale=0.5).transpose(1, 2).requires_grad_(True)
    sinks = randn(1, LENGTH, HEADS).transpose(1, 2).unsqueeze(-1).requires_grad_(True)
    inputs = (query, key, value, position_bias, sinks)
    out = flash_attn.inkling2_triton_attention(*inputs, HEAD_DIM**-0.5, window)
    return [out, *torch.autograd.grad(out, inputs, randn(*out.shape))]


def _attention_under(configs: dict, window: int | None) -> list[torch.Tensor]:
    for name, kernel in KERNELS.items():
        kernel.configs, kernel.cache = [configs[name]], {}
    return _attention(window)


def check_configs_agree(name: str, window: int | None) -> None:
    """Each of ``name``'s configs against its first, the other kernels held at their first."""
    tuned = {kernel_name: list(kernel.configs) for kernel_name, kernel in KERNELS.items()}
    firsts = {kernel_name: configs[0] for kernel_name, configs in tuned.items()}
    try:
        reference = _attention_under(firsts, window)
        for config in tuned[name][1:]:
            outputs = _attention_under({**firsts, name: config}, window)
            for label, got, want in zip(OUTPUTS, outputs, reference, strict=True):
                gap = (got.float() - want.float()).abs().max().item()
                assert torch.equal(got, want), f"{name} under {config}: {label} differs by up to {gap:.3e}"
    finally:
        for kernel_name, kernel in KERNELS.items():
            kernel.configs, kernel.cache = tuned[kernel_name], {}


@gpu_test_main(exact_world_size=1, prefix="inkling2_flash_attn_configs", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name in KERNELS:
        for kind, window in (("sliding", WINDOW), ("full", None)):
            record_check(checks, f"configs_agree[{name}-{kind}]", lambda: check_configs_agree(name, window))
    return {"checks": checks}


if __name__ == "__main__":
    run()
