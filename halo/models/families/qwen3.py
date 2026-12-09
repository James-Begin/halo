"""Fused CUDA forward patches for dense Qwen3: recompute-GLU ``down_proj`` (for both native ``Qwen3MLP`` and
``LigerSwiGLUMLP``), bidirectional sub-layer selective GC, torch's fused kernel for the decoder layer's hidden-width
norms, and native Liger RMSNorm/RoPE when Liger has not already replaced them."""

from __future__ import annotations

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.rope import LigerRopeFunction
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.fused_lora import fused_glu_down_proj
from halo.models.gradient_checkpointing import (
    patch_layer_forward,
    run_attn_block_with_selective_gc,
    run_mlp_with_selective_gc,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_GLU_MUL_ATTR = "_halo_qwen3_glu_mul"
_SILU_COMBINE = resolve_fused_glu_mul(torch.nn.functional.silu)
_UPSTREAM_RMS_NORM_FORWARD = qwen3_modeling.Qwen3RMSNorm.forward
_UPSTREAM_MLP_FORWARD = qwen3_modeling.Qwen3MLP.forward
_UPSTREAM_LIGER_SWIGLU_FORWARD = LigerSwiGLUMLP.forward
_UPSTREAM_APPLY_ROPE = qwen3_modeling.apply_rotary_pos_emb
_UPSTREAM_DECODER_LAYER_FORWARD = qwen3_modeling.Qwen3DecoderLayer.forward
# The norm classes a Qwen3 decoder layer holds, before and after upstream Liger swaps its own in.
_RMS_NORM_CLASSES = (qwen3_modeling.Qwen3RMSNorm, LigerRMSNorm)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda and hidden_states.dtype == self.weight.dtype:
        return LigerRMSNormFunction.apply(hidden_states, self.weight, self.variance_epsilon, 0.0, "llama", True, None)
    return _UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _mlp_forward_impl(self, x: torch.Tensor) -> torch.Tensor:
    glu = getattr(self, _GLU_MUL_ATTR, None)
    if glu is None:
        glu = resolve_fused_glu_mul(getattr(self, "act_fn", None))
        setattr(self, _GLU_MUL_ATTR, glu or False)
    if glu and x.is_cuda:
        return fused_glu_down_proj(glu, self.gate_proj(x), self.up_proj(x), self.down_proj)
    return _UPSTREAM_MLP_FORWARD(self, x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return run_mlp_with_selective_gc(self, x, _mlp_forward_impl)


def _liger_swiglu_forward_impl(self, x: torch.Tensor) -> torch.Tensor:
    if _SILU_COMBINE and x.is_cuda:
        return fused_glu_down_proj(_SILU_COMBINE, self.gate_proj(x), self.up_proj(x), self.down_proj)
    return _UPSTREAM_LIGER_SWIGLU_FORWARD(self, x)


def _liger_swiglu_forward(self, x: torch.Tensor) -> torch.Tensor:
    return run_mlp_with_selective_gc(self, x, _liger_swiglu_forward_impl)


def _apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    if q.is_cuda:
        return LigerRopeFunction.apply(q, k, cos, sin, position_ids, unsqueeze_dim)
    if position_ids is None:
        return _UPSTREAM_APPLY_ROPE(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    return _UPSTREAM_APPLY_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)


def _hidden_norm(norm: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """``norm(hidden_states)`` for a hidden-width norm, on torch's fused kernel where the module adds nothing to it (no
    hook, no sharded weight). That kernel multiplies the weight in fp32 before its one rounding, where Qwen3's norm and
    Liger's llama mode round the normalized activations first, so it lands nearer an fp64 norm. At this width it runs
    as fast on the GPU as Liger's for a third of the host time; the head-width q and k norms keep their modules, whose
    Liger block kernel runs them faster than torch's."""
    weight = getattr(norm, "weight", None)
    if (
        hidden_states.is_cuda
        and isinstance(norm, _RMS_NORM_CLASSES)
        and not (norm._forward_hooks or norm._forward_pre_hooks)
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.dtype == hidden_states.dtype
    ):
        return torch.nn.functional.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, norm.variance_epsilon)
    return norm(hidden_states)


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    def _attn_block(inp: torch.Tensor) -> torch.Tensor:
        normed = _hidden_norm(self.input_layernorm, inp)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        return inp + attn_out

    hidden_states = run_attn_block_with_selective_gc(self, hidden_states, _attn_block)
    residual = hidden_states
    hidden_states = _hidden_norm(self.post_attention_layernorm, hidden_states)
    hidden_states = self.mlp(hidden_states)
    return residual + hidden_states


def apply_qwen3_patches() -> None:
    """Install fused Qwen3 CUDA kernels and sub-layer selective GC hooks (preserving Liger RMSNorm/RoPE). Idempotent."""
    if qwen3_modeling.Qwen3RMSNorm.forward is _UPSTREAM_RMS_NORM_FORWARD:
        patch_layer_forward(qwen3_modeling.Qwen3RMSNorm, _rms_norm_forward)
    if qwen3_modeling.Qwen3MLP.forward is _UPSTREAM_MLP_FORWARD:
        patch_layer_forward(qwen3_modeling.Qwen3MLP, _mlp_forward)
    if LigerSwiGLUMLP.forward is _UPSTREAM_LIGER_SWIGLU_FORWARD:
        patch_layer_forward(LigerSwiGLUMLP, _liger_swiglu_forward)
    if qwen3_modeling.apply_rotary_pos_emb is _UPSTREAM_APPLY_ROPE:
        qwen3_modeling.apply_rotary_pos_emb = _apply_rotary_pos_emb
    if qwen3_modeling.Qwen3DecoderLayer.forward is _UPSTREAM_DECODER_LAYER_FORWARD:
        verify_upstream_parameters(
            qwen3_modeling.Qwen3DecoderLayer.forward,
            (
                "self",
                "hidden_states",
                "attention_mask",
                "position_ids",
                "cache",
                "use_cache",
                "position_embeddings",
                "kwargs",
            ),
            "_decoder_layer_forward",
        )
        qwen3_modeling.Qwen3DecoderLayer._halo_supports_attn_only_gc = True
        patch_layer_forward(qwen3_modeling.Qwen3DecoderLayer, _decoder_layer_forward)
