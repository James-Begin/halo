#!/usr/bin/env python
"""A dense Qwen3 decoder layer runs its two hidden-width norms on torch's fused kernel and its head-width q and k norms
on their Liger modules. The fused norm lands nearer an fp64 norm than Liger's llama mode, and a norm carrying a hook
stays on its module."""

from unittest.mock import patch

import torch
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from transformers.models.qwen3 import modeling_qwen3

from halo.models.families import qwen3 as qwen3_patch
from tests.common.harness import gpu_test_main, record_check

HIDDEN, EPS = 2560, 1e-6


def _liger_norm(width: int, seed: int) -> LigerRMSNorm:
    norm = LigerRMSNorm(width, eps=EPS).to("cuda", torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.5 * torch.randn(width, generator=torch.Generator().manual_seed(seed)))
    return norm


def _rows(seed: int, shape=(2, 384, HIDDEN)) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (3 * torch.randn(shape, generator=generator, device="cuda")).to(torch.bfloat16)


def test_hidden_norm_runs_the_fused_kernel() -> None:
    norm, x = _liger_norm(HIDDEN, 0), _rows(0)
    with patch.object(LigerRMSNormFunction, "apply", wraps=LigerRMSNormFunction.apply) as liger:
        out = qwen3_patch._hidden_norm(norm, x)
    assert liger.call_count == 0
    assert torch.equal(out, torch.nn.functional.rms_norm(x, (HIDDEN,), norm.weight, EPS))


def test_fused_norm_is_nearer_fp64_than_llama_mode() -> None:
    norm, x = _liger_norm(HIDDEN, 1), _rows(1)
    x64, w64 = x.double(), norm.weight.detach().double()
    reference = w64 * x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + EPS)
    fused_error = (qwen3_patch._hidden_norm(norm, x).double() - reference).abs().mean()
    llama_error = (norm(x).double() - reference).abs().mean()
    assert fused_error < 0.8 * llama_error, (fused_error.item(), llama_error.item())


def test_gradients_match_liger_to_rounding() -> None:
    norm, x, grad = _liger_norm(HIDDEN, 2), _rows(2), _rows(3)
    results = []
    for run in (lambda t: qwen3_patch._hidden_norm(norm, t), norm):
        inp = x.clone().requires_grad_()
        norm.weight.grad = None
        run(inp).backward(grad.clone())
        results.append((inp.grad, norm.weight.grad.clone()))
    for name, a, b in zip(("dx", "dw"), *results, strict=True):
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2 * b.float().abs().max().item(), msg=name)


def test_hooked_norm_stays_on_its_module() -> None:
    norm, x = _liger_norm(HIDDEN, 4), _rows(4)
    seen = []
    norm.register_forward_hook(lambda module, args, out: seen.append(out))
    out = qwen3_patch._hidden_norm(norm, x)
    assert len(seen) == 1 and seen[0] is out


def test_decoder_layer_routes_only_the_head_width_norms_to_liger() -> None:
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
    with patch.object(modeling_qwen3, "Qwen3RMSNorm", LigerRMSNorm):
        layer = modeling_qwen3.Qwen3DecoderLayer(config, layer_idx=0).to("cuda", torch.bfloat16)
    rotary = modeling_qwen3.Qwen3RotaryEmbedding(config).to("cuda")
    x = _rows(5, (2, 64, 256))
    position_ids = torch.arange(64, device="cuda").expand(2, -1)
    cos, sin = rotary(x, position_ids)
    with patch.object(LigerRMSNormFunction, "apply", wraps=LigerRMSNormFunction.apply) as liger:
        out = qwen3_patch._decoder_layer_forward(
            layer, x, position_ids=position_ids, position_embeddings=(cos, sin), attention_mask=None
        )
    widths = sorted(call.args[1].shape[0] for call in liger.call_args_list)
    assert widths == [64, 64], f"Liger ran norms of widths {widths}, not just the q and k norms"
    assert out.shape == x.shape and torch.isfinite(out).all()


@gpu_test_main(exact_world_size=1, prefix="qwen3_hidden_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "hidden_norm_runs_the_fused_kernel", test_hidden_norm_runs_the_fused_kernel)
    record_check(checks, "fused_norm_is_nearer_fp64_than_llama_mode", test_fused_norm_is_nearer_fp64_than_llama_mode)
    record_check(checks, "gradients_match_liger_to_rounding", test_gradients_match_liger_to_rounding)
    record_check(checks, "hooked_norm_stays_on_its_module", test_hooked_norm_stays_on_its_module)
    record_check(
        checks,
        "decoder_layer_routes_only_the_head_width_norms",
        test_decoder_layer_routes_only_the_head_width_norms_to_liger,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
