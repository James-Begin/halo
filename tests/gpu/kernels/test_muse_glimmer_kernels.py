#!/usr/bin/env python
"""qk_norm_rope on Muse Glimmer's weightless q/k norm and query scale against the stock norm, the scale and Liger's
RoPE, on a RoPE layer and a NoPE one; the patched Muse Glimmer attention, which runs it, against the upstream forward,
and the scaling it hands the attention kernel; and the centered norms on DTensor inputs, which take the eager path."""

import torch
from liger_kernel.ops.rope import LigerRopeFunction
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_muse_glimmer import centered_rms_norm, centered_rms_norm_residual_add
from halo.kernels.qk_norm_rope import qk_norm_rope
from halo.models.families import muse_glimmer as muse_glimmer_patch
from tests.common.harness import gpu_test_main, record_check

EPS = 1e-5
# Muse-Glimmer-30B's qk_scale_factor.
QK_SCALE = 3.87
_UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward


def _stock_norm(x: torch.Tensor) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.pow(x32.pow(2).mean(-1, keepdim=True) + EPS, -0.5)).type_as(x)


def _case(seed: int, batch=2, seq=96, q_heads=32, k_heads=2, head_dim=128):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = (3 * torch.randn(batch, seq, q_heads, head_dim, generator=generator, device="cuda")).to(torch.bfloat16)
    k = (3 * torch.randn(batch, seq, k_heads, head_dim, generator=generator, device="cuda")).to(torch.bfloat16)
    positions = torch.arange(seq, device="cuda", dtype=torch.float32)[None].expand(batch, -1)
    freqs = positions[..., None] / (5e5 ** (torch.arange(0, head_dim, 2, device="cuda") / head_dim))
    angles = torch.cat((freqs, freqs), dim=-1)
    return q, k, angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)


def _reference(x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, scale: float) -> torch.Tensor:
    x64 = x.double()
    normed = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + EPS) * scale
    if cos is None:
        return normed
    half = normed.shape[-1] // 2
    rotated = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
    return normed * cos.double()[:, :, None] + rotated * sin.double()[:, :, None]


def _stock(q, k, cos, sin):
    qn, kn = _stock_norm(q) * QK_SCALE, _stock_norm(k)
    if cos is None:
        return qn, kn
    q_out, k_out = LigerRopeFunction.apply(qn.transpose(1, 2), kn.transpose(1, 2), cos, sin)
    return q_out.transpose(1, 2), k_out.transpose(1, 2)


def _fused(q, k, cos, sin):
    return qk_norm_rope(q, k, None, None, cos, sin, EPS, EPS, QK_SCALE)


def _run(fn, q, k, cos, sin, grads):
    q, k = q.clone().requires_grad_(), k.clone().requires_grad_()
    q_out, k_out = fn(q, k, cos, sin)
    torch.autograd.backward((q_out, k_out), grads)
    return q_out.detach(), k_out.detach(), q.grad, k.grad


def _check_against_stock(rope: bool) -> None:
    q, k, cos, sin = _case(0 if rope else 1)
    if not rope:
        cos = sin = None
    generator = torch.Generator(device="cuda").manual_seed(99)
    grads = tuple(torch.randn(t.shape, generator=generator, device="cuda").to(torch.bfloat16) for t in (q, k))
    fused, stock = _run(_fused, q, k, cos, sin, grads), _run(_stock, q, k, cos, sin, grads)
    for name, x, scale, a, b in zip(("q", "k"), (q, k), (QK_SCALE, 1.0), fused[:2], stock[:2], strict=True):
        torch.testing.assert_close(a, b, rtol=1.6e-2, atol=1e-2 * scale, msg=name)
        # Liger's RoPE rounds each product to bf16 and the kernel rounds once, so the rotated outputs differ in the
        # last bit; the bar is the exact result.
        ref = _reference(x, cos, sin, scale)
        fused_error, stock_error = (a.double() - ref).abs().mean(), (b.double() - ref).abs().mean()
        assert fused_error <= 1.02 * stock_error, (name, fused_error.item(), stock_error.item())
        if not rope:
            assert (a == b).float().mean() > 0.99, f"{name}: {(a != b).float().mean().item():.4f} of outputs differ"
    for name, a, b in zip(("dq", "dk"), fused[2:], stock[2:], strict=True):
        scale = b.float().abs().max().item()
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2 * scale, msg=name)


def test_weightless_norm_and_rope_match_the_stock_norm_and_liger_rope() -> None:
    _check_against_stock(rope=True)


def test_nope_layer_normalizes_without_rotating() -> None:
    _check_against_stock(rope=False)


def test_norm_weights_must_come_in_pairs() -> None:
    q, k, cos, sin = _case(2)
    weight = torch.ones(q.shape[-1], device="cuda", dtype=q.dtype)
    for args in ((weight, None, cos, sin), (None, None, cos, None)):
        try:
            qk_norm_rope(q, k, *args, EPS, EPS)
        except ValueError:
            continue
        raise AssertionError(f"qk_norm_rope accepted an unpaired argument set {[a is None for a in args]}")


def _attention(seed: int) -> modeling_muse_glimmer.MuseGlimmerTextAttention:
    config = modeling_muse_glimmer.MuseGlimmerTextConfig(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=1,
        rms_norm_eps=EPS,
        layer_types=["full_attention"],
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    return modeling_muse_glimmer.MuseGlimmerTextAttention(config, layer_idx=0).to("cuda", torch.bfloat16)


def _check_attention(rope: bool) -> None:
    muse_glimmer_patch.apply_muse_glimmer_patches()
    attention = _attention(3)
    rotary = modeling_muse_glimmer.MuseGlimmerTextRotaryEmbedding(attention.config).to("cuda")
    x = (2 * torch.randn(2, 48, 256, device="cuda")).to(torch.bfloat16)
    position_embeddings = rotary(x, torch.arange(48, device="cuda").expand(2, -1)) if rope else None
    grad = torch.randn(2, 48, 256, device="cuda").to(torch.bfloat16)
    results = []
    for forward in (type(attention).forward, _UPSTREAM_ATTENTION_FORWARD):
        attention.zero_grad()
        inputs = x.clone().requires_grad_()
        out, _ = forward(attention, inputs, position_embeddings, None)
        out.backward(grad)
        results.append((out.detach(), inputs.grad, attention.q_proj.weight.grad.clone()))
    for name, a, b in zip(("out", "dx", "dq_proj"), *results, strict=True):
        scale = b.float().abs().max().item()
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2 * scale, msg=name)


def test_patched_attention_matches_upstream_on_a_rope_layer() -> None:
    _check_attention(rope=True)


def test_patched_attention_matches_upstream_on_a_nope_layer() -> None:
    _check_attention(rope=False)


def test_attention_keeps_the_module_scaling() -> None:
    """qk_scale_factor stays out of the attention call's scaling, as the FlexAttention warm-up compiles for the
    module's own."""
    muse_glimmer_patch.apply_muse_glimmer_patches()
    scalings = []

    def spy(module, *args, scaling=None, **kwargs):
        scalings.append(scaling)
        return sdpa_attention_forward(module, *args, scaling=scaling, **kwargs)

    ALL_ATTENTION_FUNCTIONS.register("halo_test_scaling_spy", spy)
    attention = _attention(4)
    attention.config._attn_implementation = "halo_test_scaling_spy"
    x = torch.randn(1, 32, 256, device="cuda").to(torch.bfloat16)
    attention(x, None, None)
    assert scalings == [attention.scaling], (scalings, attention.scaling)


def test_centered_norms_take_the_eager_path_on_dtensors() -> None:
    mesh = init_device_mesh("cuda", (1,))
    x = torch.randn(4, 96, 256, device="cuda").to(torch.bfloat16)
    residual = torch.randn_like(x)
    weight = 0.1 * torch.randn(256, device="cuda").to(torch.bfloat16)
    expected = centered_rms_norm(x, weight, EPS)
    expected_add = centered_rms_norm_residual_add(x, residual, weight, EPS)
    dx, dresidual, dweight = (distribute_tensor(t, mesh, [Replicate()]) for t in (x, residual, weight))
    got = centered_rms_norm(dx, dweight, EPS)
    got_add = centered_rms_norm_residual_add(dx, dresidual, dweight, EPS)
    for name, a, b in (("norm", got, expected), ("norm_residual_add", got_add, expected_add)):
        torch.testing.assert_close(a.to_local(), b, rtol=1.6e-2, atol=1e-2, msg=name)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "weightless_norm_and_rope_match_the_stock_norm_and_liger_rope",
        test_weightless_norm_and_rope_match_the_stock_norm_and_liger_rope,
    )
    record_check(checks, "nope_layer_normalizes_without_rotating", test_nope_layer_normalizes_without_rotating)
    record_check(checks, "norm_weights_must_come_in_pairs", test_norm_weights_must_come_in_pairs)
    record_check(
        checks,
        "patched_attention_matches_upstream_on_a_rope_layer",
        test_patched_attention_matches_upstream_on_a_rope_layer,
    )
    record_check(
        checks,
        "patched_attention_matches_upstream_on_a_nope_layer",
        test_patched_attention_matches_upstream_on_a_nope_layer,
    )
    record_check(checks, "attention_keeps_the_module_scaling", test_attention_keeps_the_module_scaling)
    record_check(
        checks, "centered_norms_take_the_eager_path_on_dtensors", test_centered_norms_take_the_eager_path_on_dtensors
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
