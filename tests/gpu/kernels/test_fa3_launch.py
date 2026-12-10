#!/usr/bin/env python
"""FA3's direct launch matches transformers' own ``flash_attention_3`` interface bit for bit, output and every input
gradient under the deterministic backward, on the calls it takes: one packed varlen row, a dense batch and a sliding
window, and a query and key whose last dimension is strided. The default backward accumulates dQ with atomics, so
there the output matches bit for bit and the gradients to bf16 rounding. A masked call stays on transformers'
interface."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.hardware import is_hopper_gpu
from halo.models.attention import fa3_launch
from halo.models.attention.backend_setup import patch_transformers_fa3_interface
from tests.common.attention_kernels import kernel_calls
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HEADS, KV_HEADS, HEAD_DIM = 32, 8, 128


def _qkv(batch: int, seq: int, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(batch, heads, seq, HEAD_DIM, generator=generator, device="cuda", dtype=torch.bfloat16)
        for heads in (HEADS, KV_HEADS, KV_HEADS)
    ]


def _run(interface, inputs, seed: int, **kwargs) -> list[torch.Tensor]:
    """The output and the query, key and value gradients under a fixed upstream gradient."""
    q, k, v = (x.detach().clone().requires_grad_() for x in inputs)
    module = SimpleNamespace(is_causal=True, config=SimpleNamespace(_attn_implementation="flash_attention_3"))
    out, _ = interface(module, q, k, v, kwargs.pop("attention_mask", None), scaling=HEAD_DIM**-0.5, **kwargs)
    grad = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(seed + 1), device="cuda")
    out.backward(grad.to(out.dtype))
    return [out.detach(), q.grad, k.grad, v.grad]


def _direct_matches_transformers(inputs, seed: int, **kwargs) -> None:
    """Bit for bit under the deterministic backward."""
    kwargs.setdefault("deterministic", True)
    direct = fa3_launch.build_fa3_attention_forward(flash_attention_forward)
    with patch.object(fa3_launch.Fa3Attention, "apply", wraps=fa3_launch.Fa3Attention.apply) as launch:
        got = _run(direct, inputs, seed, **dict(kwargs))
    assert launch.call_count == 1, f"the direct path took {launch.call_count} launches, not 1"
    expected = _run(flash_attention_forward, inputs, seed, **dict(kwargs))
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, expected, strict=True):
        assert a.shape == b.shape and torch.equal(a, b), f"{name} differs: max {(a.float() - b.float()).abs().max()}"


def test_varlen_row_matches() -> None:
    seq = 1024
    cu = torch.tensor([0, 300, 700, seq], dtype=torch.int32, device="cuda")
    _direct_matches_transformers(
        _qkv(1, seq, 0),
        0,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=400,
        max_length_k=400,
        position_ids=torch.arange(seq, device="cuda").unsqueeze(0),
    )


def test_dense_batch_matches() -> None:
    _direct_matches_transformers(_qkv(3, 640, 2), 2)


def test_sliding_window_matches() -> None:
    _direct_matches_transformers(_qkv(2, 768, 4), 4, sliding_window=128)


def test_strided_inputs_match() -> None:
    """A query and key whose head dimension is not the innermost: the launch copies them once and builds their
    gradients unit-strided as the kernel writes them. transformers' interface keeps the strided tensors for its
    backward, which then refuses them, so it runs on contiguous copies of the same values."""
    inputs = _qkv(2, 384, 12)
    strided = [x.transpose(-1, -2).contiguous().transpose(-1, -2) for x in inputs[:2]] + inputs[2:]
    assert strided[0].stride(-1) != 1 and strided[1].stride(-1) != 1
    direct = fa3_launch.build_fa3_attention_forward(flash_attention_forward)
    got = _run(direct, strided, 12, deterministic=True)
    expected = _run(flash_attention_forward, inputs, 12, deterministic=True)
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, expected, strict=True):
        assert torch.equal(a, b), f"{name} differs: max {(a.float() - b.float()).abs().max()}"


def test_default_backward_matches_to_rounding() -> None:
    inputs = _qkv(2, 512, 6)
    got = _run(fa3_launch.build_fa3_attention_forward(flash_attention_forward), inputs, 6)
    expected = _run(flash_attention_forward, inputs, 6)
    assert torch.equal(got[0], expected[0])
    for name, a, b in zip(("dq", "dk", "dv"), got[1:], expected[1:], strict=True):
        torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-2, msg=f"{name} differs")


def test_masked_call_stays_on_transformers() -> None:
    inputs = _qkv(2, 256, 8)
    mask = torch.ones(2, 256, dtype=torch.long, device="cuda")
    mask[1, 200:] = 0
    direct = fa3_launch.build_fa3_attention_forward(flash_attention_forward)
    with patch.object(fa3_launch.Fa3Attention, "apply", wraps=fa3_launch.Fa3Attention.apply) as launch:
        got = _run(direct, inputs, 8, attention_mask=mask, deterministic=True)
    assert launch.call_count == 0
    expected = _run(flash_attention_forward, inputs, 8, attention_mask=mask, deterministic=True)
    assert all(torch.equal(a, b) for a, b in zip(got, expected, strict=True))


def test_wrapped_entry_point_sees_every_call() -> None:
    """A hook on flash_attn_interface's entry points, as kernel_calls sets, sends the call through transformers."""
    inputs = _qkv(1, 256, 11)
    direct = fa3_launch.build_fa3_attention_forward(flash_attention_forward)
    with (
        kernel_calls() as calls,
        patch.object(fa3_launch.Fa3Attention, "apply", wraps=fa3_launch.Fa3Attention.apply) as launch,
    ):
        got = _run(direct, inputs, 11, deterministic=True)
    assert launch.call_count == 0 and calls == {"flash_attention_3": 1}, f"{launch.call_count} launches, {dict(calls)}"
    with patch.object(fa3_launch.Fa3Attention, "apply", wraps=fa3_launch.Fa3Attention.apply) as launch:
        again = _run(direct, inputs, 11, deterministic=True)
    assert launch.call_count == 1, "the direct path stayed off after the hook was removed"
    assert all(torch.equal(a, b) for a, b in zip(got, again, strict=True))


def test_patch_registers_the_direct_interface() -> None:
    patch_transformers_fa3_interface()
    patch_transformers_fa3_interface()
    registered = ALL_ATTENTION_FUNCTIONS["flash_attention_3"]
    assert getattr(registered, "_halo_fa3_launch", False)
    inputs = _qkv(2, 256, 10)
    with patch.object(fa3_launch.Fa3Attention, "apply", wraps=fa3_launch.Fa3Attention.apply) as launch:
        got = _run(registered, inputs, 10, deterministic=True)
    assert launch.call_count == 1
    expected = _run(flash_attention_forward, inputs, 10, deterministic=True)
    assert all(torch.equal(a, b) for a, b in zip(got, expected, strict=True))


@gpu_test_main(exact_world_size=1, prefix="fa3_launch", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        log("SKIP: FA3 runs on Hopper only")
        sys.exit(0)
    checks: dict[str, bool] = {}
    record_check(checks, "varlen_row_matches", test_varlen_row_matches)
    record_check(checks, "dense_batch_matches", test_dense_batch_matches)
    record_check(checks, "sliding_window_matches", test_sliding_window_matches)
    record_check(checks, "strided_inputs_match", test_strided_inputs_match)
    record_check(checks, "default_backward_matches_to_rounding", test_default_backward_matches_to_rounding)
    record_check(checks, "masked_call_stays_on_transformers", test_masked_call_stays_on_transformers)
    record_check(checks, "wrapped_entry_point_sees_every_call", test_wrapped_entry_point_sees_every_call)
    record_check(checks, "patch_registers_the_direct_interface", test_patch_registers_the_direct_interface)
    return {"checks": checks}


if __name__ == "__main__":
    run()
