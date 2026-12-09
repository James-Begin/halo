#!/usr/bin/env python
"""qk_norm_rope against Liger's q/k RMSNorm and RoPE kernels, the two launches it replaces, and against fp64; and dense
Qwen3 attention running it in place of those launches, with a hooked norm left on its module."""

from unittest.mock import patch

import torch
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.rope import LigerRopeFunction
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.qk_norm_rope import qk_norm_rope
from halo.models.families import qwen3 as qwen3_patch
from tests.common.harness import gpu_test_main, record_check

EPS = 1e-6


def _case(seed: int, batch=2, seq=96, q_heads=32, k_heads=8, head_dim=128, cos_batch=1):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (scale * torch.randn(shape, generator=generator, device="cuda")).to(torch.bfloat16)

    q, k = randn(batch, seq, q_heads, head_dim, scale=3.0), randn(batch, seq, k_heads, head_dim, scale=3.0)
    q_weight, k_weight = 1 + 0.5 * randn(head_dim), 1 + 0.5 * randn(head_dim)
    positions = (
        torch.arange(seq, device="cuda", dtype=torch.float32)
        + 17 * torch.arange(cos_batch, device="cuda", dtype=torch.float32)[:, None]
    )
    freqs = positions[..., None] / (1e6 ** (torch.arange(0, head_dim, 2, device="cuda") / head_dim))
    angles = torch.cat((freqs, freqs), dim=-1)
    return q, k, q_weight, k_weight, angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)


def _liger(q, k, q_weight, k_weight, cos, sin):
    qn = LigerRMSNormFunction.apply(q, q_weight, EPS, 0.0, "llama", False, None)
    kn = LigerRMSNormFunction.apply(k, k_weight, EPS, 0.0, "llama", False, None)
    q_out, k_out = LigerRopeFunction.apply(qn.transpose(1, 2), kn.transpose(1, 2), cos, sin)
    return q_out.transpose(1, 2), k_out.transpose(1, 2)


def _fused(q, k, q_weight, k_weight, cos, sin):
    return qk_norm_rope(q, k, q_weight, k_weight, cos, sin, EPS, EPS)


def _run(fn, case, grads, weights_train=True):
    q, k, q_weight, k_weight, cos, sin = (t.clone() for t in case)
    for t in (q, k):
        t.requires_grad_()
    for t in (q_weight, k_weight):
        t.requires_grad_(weights_train)
    q_out, k_out = fn(q, k, q_weight, k_weight, cos, sin)
    torch.autograd.backward((q_out, k_out), grads)
    return q_out.detach(), k_out.detach(), q.grad, k.grad, q_weight.grad, k_weight.grad


def _check_against_liger(case, weights_train=True) -> None:
    generator = torch.Generator(device="cuda").manual_seed(99)
    grads = tuple(torch.randn(t.shape, generator=generator, device="cuda").to(torch.bfloat16) for t in case[:2])
    fused = _run(_fused, case, grads, weights_train)
    liger = _run(_liger, case, grads, weights_train)
    for name, a, b in zip(("q", "k"), fused[:2], liger[:2], strict=True):
        assert (a == b).float().mean() > 0.99, f"{name}: {(a != b).float().mean().item():.4f} of outputs differ"
        torch.testing.assert_close(a, b, rtol=1.6e-2, atol=1e-2, msg=name)
    for name, a, b in zip(("dq", "dk", "dq_weight", "dk_weight"), fused[2:], liger[2:], strict=True):
        if b is None:
            assert a is None, f"{name}: a frozen weight got a gradient"
            continue
        scale = b.float().abs().max().item()
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2 * scale, msg=name)


def test_matches_liger_at_qwen3_4b_heads() -> None:
    _check_against_liger(_case(0))


def test_matches_liger_with_odd_head_counts_and_per_row_rotary() -> None:
    _check_against_liger(_case(1, batch=3, seq=40, q_heads=6, k_heads=3, head_dim=64, cos_batch=3))


def test_frozen_norm_weights_take_no_gradient() -> None:
    _check_against_liger(_case(2), weights_train=False)


def test_no_further_from_fp64_than_liger() -> None:
    q, k, q_weight, k_weight, cos, sin = _case(3)

    def reference(x, w):
        x64 = x.double()
        normed = w.double() * x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + EPS)
        c, s = cos.double()[:, :, None, :], sin.double()[:, :, None, :]
        half = normed.shape[-1] // 2
        rotated = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
        return normed * c + rotated * s

    with torch.no_grad():
        fused = _fused(q, k, q_weight, k_weight, cos, sin)
        liger = _liger(q, k, q_weight, k_weight, cos, sin)
    for name, x, w, a, b in zip(("q", "k"), (q, k), (q_weight, k_weight), fused, liger, strict=True):
        ref = reference(x, w)
        fused_error, liger_error = (a.double() - ref).abs().mean(), (b.double() - ref).abs().mean()
        assert fused_error <= 1.02 * liger_error, (name, fused_error.item(), liger_error.item())


def _attention(seed: int) -> tuple[modeling_qwen3.Qwen3Attention, modeling_qwen3.Qwen3RotaryEmbedding]:
    config = modeling_qwen3.Qwen3Config(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=1,
        rms_norm_eps=EPS,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    with patch.object(modeling_qwen3, "Qwen3RMSNorm", LigerRMSNorm):
        attention = modeling_qwen3.Qwen3Attention(config, layer_idx=0).to("cuda", torch.bfloat16)
    with torch.no_grad():
        for norm in (attention.q_norm, attention.k_norm):
            norm.weight.copy_(1 + 0.3 * torch.randn_like(norm.weight))
    rotary = modeling_qwen3.Qwen3RotaryEmbedding(config).to("cuda")
    return attention, rotary


def _attention_inputs(rotary):
    x = (2 * torch.randn(2, 48, 256, device="cuda")).to(torch.bfloat16)
    position_ids = torch.arange(48, device="cuda").expand(2, -1)
    return x, rotary(x, position_ids)


def test_attention_runs_one_launch_in_place_of_liger_norms_and_rope() -> None:
    qwen3_patch.apply_qwen3_patches()
    attention, rotary = _attention(4)
    x, position_embeddings = _attention_inputs(rotary)
    with (
        patch.object(LigerRMSNormFunction, "apply", wraps=LigerRMSNormFunction.apply) as norms,
        patch.object(LigerRopeFunction, "apply", wraps=LigerRopeFunction.apply) as ropes,
    ):
        out, _ = attention(x, position_embeddings, None)
    assert norms.call_count == 0 and ropes.call_count == 0, (norms.call_count, ropes.call_count)
    upstream, _ = qwen3_patch._UPSTREAM_ATTENTION_FORWARD(attention, x, position_embeddings, None)
    torch.testing.assert_close(out, upstream, rtol=1.6e-2, atol=1e-2)


def test_hooked_norm_keeps_the_stock_forward() -> None:
    qwen3_patch.apply_qwen3_patches()
    attention, rotary = _attention(5)
    x, position_embeddings = _attention_inputs(rotary)
    seen = []
    attention.q_norm.register_forward_hook(lambda module, args, out: seen.append(out))
    out, _ = attention(x, position_embeddings, None)
    assert len(seen) == 1, "the hooked q_norm did not run as a module"
    upstream, _ = qwen3_patch._UPSTREAM_ATTENTION_FORWARD(attention, x, position_embeddings, None)
    assert torch.equal(out, upstream)


@gpu_test_main(exact_world_size=1, prefix="qk_norm_rope", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_liger_at_qwen3_4b_heads", test_matches_liger_at_qwen3_4b_heads)
    record_check(
        checks,
        "matches_liger_with_odd_head_counts_and_per_row_rotary",
        test_matches_liger_with_odd_head_counts_and_per_row_rotary,
    )
    record_check(checks, "frozen_norm_weights_take_no_gradient", test_frozen_norm_weights_take_no_gradient)
    record_check(checks, "no_further_from_fp64_than_liger", test_no_further_from_fp64_than_liger)
    record_check(
        checks,
        "attention_runs_one_launch_in_place_of_liger_norms_and_rope",
        test_attention_runs_one_launch_in_place_of_liger_norms_and_rope,
    )
    record_check(checks, "hooked_norm_keeps_the_stock_forward", test_hooked_norm_keeps_the_stock_forward)
    return {"checks": checks}


if __name__ == "__main__":
    run()
