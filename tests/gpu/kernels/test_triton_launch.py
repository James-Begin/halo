#!/usr/bin/env python
"""CachedLaunchKernel against Triton's own launch: each constexpr value, launch option, pointer alignment and int class
gets its own binary, every launch after the first of a key skips Triton's binder, a launch hook still fires, and an
argument the key cannot read takes Triton's path."""

from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton import knobs

from halo.kernels.triton_launch import CachedLaunchKernel, cached_launch
from tests.common.harness import gpu_test_main, record_check


@triton.jit
def _scaled_rows_kernel(x_ptr, out_ptr, n_cols, stride, scale, BLOCK: tl.constexpr, SQUARE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    if SQUARE:
        x = x * x
    tl.store(out_ptr + row * stride + cols, (x * scale).to(out_ptr.dtype.element_ty), mask=mask)


_cached = cached_launch(_scaled_rows_kernel)


def _launch(kernel, x: torch.Tensor, n_cols: int, block: int, square: bool, **options) -> torch.Tensor:
    out = torch.zeros_like(x)
    kernel[(x.shape[0],)](x, out, n_cols, x.stride(0), 0.5, block, SQUARE=square, **options)
    return out


def _calls(x: torch.Tensor, n_cols: int, block: int, square: bool, **options) -> None:
    """The cached launch, twice so the second takes the direct path, against Triton's."""
    expected = _launch(_scaled_rows_kernel, x, n_cols, block, square, **options)
    for _ in range(2):
        got = _launch(_cached, x, n_cols, block, square, **options)
        assert torch.equal(got, expected), (n_cols, block, square, options, (got - expected).abs().max().item())


def test_each_specialization_matches_triton() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    base = torch.randn(8 * 300 + 8, generator=generator, device="cuda").to(torch.bfloat16)
    aligned, misaligned = base[: 8 * 300].view(8, 300), base[1 : 8 * 300 + 1].view(8, 300)
    # A BLOCK below the row width writes part of it, so a binary reused across BLOCK values shows.
    for x in (aligned, misaligned):
        for block in (128, 512):
            for square in (False, True):
                _calls(x, min(block, 300), block, square)
    _calls(aligned, 1, 128, False)
    _calls(aligned, 16, 128, False)
    _calls(aligned, 300, 512, False, num_warps=8)


def test_a_repeated_key_skips_the_binder() -> None:
    x = torch.randn(4, 64, device="cuda").to(torch.bfloat16)
    kernel = CachedLaunchKernel(_scaled_rows_kernel)
    _launch(kernel, x, 64, 64, False)
    with patch.object(type(_scaled_rows_kernel), "run", side_effect=AssertionError("took Triton's path")):
        _launch(kernel, x, 64, 64, False)
    assert len(kernel._device_launches(torch.cuda.current_device())) == 1


def test_a_cleared_triton_cache_clears_the_launches() -> None:
    x = torch.randn(4, 64, device="cuda").to(torch.bfloat16)
    kernel = CachedLaunchKernel(_scaled_rows_kernel)
    _launch(kernel, x, 64, 64, False)
    _scaled_rows_kernel.device_caches.clear()
    assert not kernel._device_launches(torch.cuda.current_device())
    _launch(kernel, x, 64, 64, False)
    assert len(_scaled_rows_kernel.device_caches[torch.cuda.current_device()][0]) == 1


def test_a_launch_hook_still_fires() -> None:
    x = torch.randn(4, 64, device="cuda").to(torch.bfloat16)
    kernel = CachedLaunchKernel(_scaled_rows_kernel)
    _launch(kernel, x, 64, 64, True)
    names = []

    def hook(metadata) -> None:
        names.append(metadata.get()["name"])

    knobs.runtime.launch_enter_hook.add(hook)
    try:
        _launch(kernel, x, 64, 64, True)
    finally:
        knobs.runtime.launch_enter_hook.remove(hook)
    assert names == ["_scaled_rows_kernel"], names


def test_an_unread_argument_takes_tritons_path() -> None:
    x = torch.randn(4, 64, device="cuda").to(torch.bfloat16)
    kernel = CachedLaunchKernel(_scaled_rows_kernel)
    out = torch.zeros_like(x)
    # A reinterpreted tensor is a wrapper the key does not read.
    kernel[(4,)](x, triton.reinterpret(out, tl.bfloat16), 64, x.stride(0), 0.5, 64, SQUARE=False)
    assert torch.equal(out, _launch(_scaled_rows_kernel, x, 64, 64, False))
    assert not kernel._device_launches(torch.cuda.current_device())


def test_a_pre_run_hook_takes_tritons_path() -> None:
    x = torch.randn(4, 64, device="cuda").to(torch.bfloat16)
    kernel = CachedLaunchKernel(_scaled_rows_kernel)
    _launch(kernel, x, 64, 64, False)
    seen = []
    _scaled_rows_kernel.add_pre_run_hook(lambda *args, **kwargs: seen.append(len(args)))
    try:
        _launch(kernel, x, 64, 64, False)
    finally:
        _scaled_rows_kernel.pre_run_hooks.clear()
    assert seen == [6], seen


@gpu_test_main(exact_world_size=1, prefix="triton_launch", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "each_specialization_matches_triton", test_each_specialization_matches_triton)
    record_check(checks, "a_repeated_key_skips_the_binder", test_a_repeated_key_skips_the_binder)
    record_check(checks, "a_cleared_triton_cache_clears_the_launches", test_a_cleared_triton_cache_clears_the_launches)
    record_check(checks, "a_launch_hook_still_fires", test_a_launch_hook_still_fires)
    record_check(checks, "an_unread_argument_takes_tritons_path", test_an_unread_argument_takes_tritons_path)
    record_check(checks, "a_pre_run_hook_takes_tritons_path", test_a_pre_run_hook_takes_tritons_path)
    return {"checks": checks}


if __name__ == "__main__":
    run()
