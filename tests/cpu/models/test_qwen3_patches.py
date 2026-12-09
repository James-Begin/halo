"""Unit tests for dense Qwen3 CUDA forward patches: upstream CPU fallback, idempotency, and Liger cooperation."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

from halo.models.families import qwen3 as qwen3_patch


def test_apply_qwen3_patches_preserves_existing_liger_overrides():
    def fake_rms_forward(self, x):
        return x

    def fake_mlp_forward(self, x):
        return x

    def fake_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        return q, k

    with (
        patch.object(qwen3_modeling.Qwen3RMSNorm, "forward", fake_rms_forward),
        patch.object(qwen3_modeling.Qwen3MLP, "forward", fake_mlp_forward),
        patch.object(LigerSwiGLUMLP, "forward", qwen3_patch._UPSTREAM_LIGER_SWIGLU_FORWARD),
        patch.object(qwen3_modeling, "apply_rotary_pos_emb", fake_rope),
        patch.object(qwen3_modeling.Qwen3DecoderLayer, "forward", qwen3_modeling.Qwen3DecoderLayer.forward),
        patch.object(qwen3_modeling.Qwen3Attention, "forward", qwen3_modeling.Qwen3Attention.forward),
    ):
        qwen3_patch.apply_qwen3_patches()
        assert qwen3_modeling.Qwen3RMSNorm.forward is fake_rms_forward
        assert qwen3_modeling.Qwen3MLP.forward is fake_mlp_forward
        assert LigerSwiGLUMLP.forward is qwen3_patch._liger_swiglu_forward
        assert qwen3_modeling.apply_rotary_pos_emb is fake_rope
        assert getattr(qwen3_modeling.Qwen3DecoderLayer, "_halo_supports_attn_only_gc", False) is True
        assert qwen3_modeling.Qwen3Attention.forward is qwen3_patch._attention_forward


def test_apply_qwen3_patches_hooks_liger_swiglu_even_before_liger_runs():
    with (
        patch.object(LigerSwiGLUMLP, "forward", qwen3_patch._UPSTREAM_LIGER_SWIGLU_FORWARD),
        patch.object(qwen3_modeling.Qwen3RMSNorm, "forward", lambda self, x: x),
        patch.object(qwen3_modeling, "apply_rotary_pos_emb", lambda q, k, cos, sin, **kw: (q, k)),
        patch.object(qwen3_modeling.Qwen3DecoderLayer, "forward", qwen3_modeling.Qwen3DecoderLayer.forward),
        patch.object(qwen3_modeling.Qwen3Attention, "forward", qwen3_modeling.Qwen3Attention.forward),
    ):
        qwen3_patch.apply_qwen3_patches()
        assert LigerSwiGLUMLP.forward is qwen3_patch._liger_swiglu_forward


def test_qwen3_mlp_patch_falls_back_to_upstream_on_cpu():
    cfg = qwen3_modeling.Qwen3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=1)
    mlp = qwen3_modeling.Qwen3MLP(cfg)
    x = torch.randn(2, 4, 16)
    expected = qwen3_patch._UPSTREAM_MLP_FORWARD(mlp, x)
    actual = qwen3_patch._mlp_forward(mlp, x)
    torch.testing.assert_close(actual, expected)


def test_qwen3_rope_patch_falls_back_to_upstream_on_cpu():
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    cos = torch.randn(1, 4, 8)
    sin = torch.randn(1, 4, 8)
    eq, ek = qwen3_patch._UPSTREAM_APPLY_ROPE(q, k, cos, sin)
    aq, ak = qwen3_patch._apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(aq, eq)
    torch.testing.assert_close(ak, ek)


def test_hidden_norm_stays_on_the_module_off_cuda():
    norm = qwen3_modeling.Qwen3RMSNorm(16)
    x = torch.randn(2, 4, 16)
    with patch.object(qwen3_modeling.Qwen3RMSNorm, "forward", autospec=True, return_value=x) as forward:
        assert qwen3_patch._hidden_norm(norm, x) is x
    assert forward.call_count == 1


def test_hidden_norm_leaves_other_modules_to_their_forward():
    identity = torch.nn.Identity()
    x = torch.randn(2, 4, 16)
    assert qwen3_patch._hidden_norm(identity, x) is x


def test_plain_rms_norm_is_a_llama_mode_norm_with_nothing_attached():
    assert qwen3_patch._is_plain_rms_norm(qwen3_modeling.Qwen3RMSNorm(16), torch.float32)
    assert qwen3_patch._is_plain_rms_norm(LigerRMSNorm(16), torch.float32)
    assert not qwen3_patch._is_plain_rms_norm(qwen3_modeling.Qwen3RMSNorm(16), torch.bfloat16)
    assert not qwen3_patch._is_plain_rms_norm(LigerRMSNorm(16, offset=1.0), torch.float32)
    assert not qwen3_patch._is_plain_rms_norm(LigerRMSNorm(16, casting_mode="gemma"), torch.float32)
    hooked = qwen3_modeling.Qwen3RMSNorm(16)
    hooked.register_forward_pre_hook(lambda module, args: None)
    assert not qwen3_patch._is_plain_rms_norm(hooked, torch.float32)
    replaced = qwen3_modeling.Qwen3RMSNorm(16)
    replaced.forward = lambda x: x
    assert not qwen3_patch._is_plain_rms_norm(replaced, torch.float32)


def test_plain_rms_norm_reads_the_forward_liger_binds_onto_a_qwen3_norm():
    norm = qwen3_modeling.Qwen3RMSNorm(16)
    norm.forward = LigerRMSNorm.forward.__get__(norm)
    norm.offset, norm.casting_mode = 0.0, "llama"
    assert qwen3_patch._is_plain_rms_norm(norm, torch.float32)
    norm.offset = 1.0
    assert not qwen3_patch._is_plain_rms_norm(norm, torch.float32)


def test_attention_patch_runs_the_stock_forward_off_cuda():
    config = qwen3_modeling.Qwen3Config(
        hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=8
    )
    config._attn_implementation = "eager"
    attention = qwen3_modeling.Qwen3Attention(config, layer_idx=0)
    x = torch.randn(2, 5, 32)
    position_embeddings = qwen3_modeling.Qwen3RotaryEmbedding(config)(x, torch.arange(5).expand(2, -1))
    with patch.object(qwen3_patch, "qk_norm_rope", side_effect=AssertionError("fused path taken off CUDA")) as fused:
        actual, _ = qwen3_patch._attention_forward(attention, x, position_embeddings, None)
    expected, _ = qwen3_patch._UPSTREAM_ATTENTION_FORWARD(attention, x, position_embeddings, None)
    assert fused.call_count == 0
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
