"""Fused CUDA forward patches for Muse Glimmer: native RMSNorm, fused centered ``1 + w`` RMSNorm + residual add,
fused GLU MLP, the q/k norm and RoPE as one launch, and fused attention output gating."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn.functional as F
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from liger_kernel.ops.rope import LigerRopeFunction
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.fused_lora import fused_glu_down_proj
from halo.kernels.fused_muse_glimmer import centered_rms_norm, centered_rms_norm_residual_add, gated_sigmoid_mul
from halo.kernels.qk_norm_rope import qk_norm_rope
from halo.models.gradient_checkpointing import (
    patch_layer_forward,
    run_attn_block_with_selective_gc,
    run_mlp_with_selective_gc,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)

_GLU_MUL_ATTR = "_halo_muse_glu_mul"
_UPSTREAM_APPLY_ROPE = muse_glimmer_modeling.apply_rotary_pos_emb


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return centered_rms_norm(x, self.weight, self.eps)


def _mlp_forward_impl(self, x: torch.Tensor) -> torch.Tensor:
    glu = getattr(self, _GLU_MUL_ATTR, None)
    if glu is None:
        glu = resolve_fused_glu_mul(getattr(self, "act_fn", None))
        setattr(self, _GLU_MUL_ATTR, glu or False)
    if glu:
        if x.is_cuda:
            return fused_glu_down_proj(glu, self.gate_proj(x), self.up_proj(x), self.down_proj)
        return self.down_proj(glu(self.gate_proj(x), self.up_proj(x)))
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return run_mlp_with_selective_gc(self, x, _mlp_forward_impl)


def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    if q.is_cuda:
        return LigerRopeFunction.apply(q, k, cos, sin, None, unsqueeze_dim)
    return _UPSTREAM_APPLY_ROPE(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _qk_norm_rope(norm, query, key, position_embeddings):
    """``norm`` over each head of ``query`` and ``key`` (``[batch, seq, heads, head_dim]``), then RoPE unless the layer
    is NoPE (``position_embeddings`` ``None``)."""
    if not query.is_cuda:
        query, key = norm(query), norm(key)
        if position_embeddings is None:
            return query, key
        cos, sin = position_embeddings
        return _UPSTREAM_APPLY_ROPE(query, key, cos, sin, unsqueeze_dim=2)
    weight = norm.weight if norm.with_scale else None
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    return qk_norm_rope(query, key, weight, weight, cos, sin, norm.eps, norm.eps)


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # The q/k norm and RoPE run on contiguous [B, S, H, D] before the transpose, and qk_scale_factor folds into the
    # attention scaling (RoPE is linear and attention scores are linear in Q).
    query_states, key_states = _qk_norm_rope(
        self.qk_norm,
        self.q_proj(hidden_states).view(hidden_shape),
        self.k_proj(hidden_states).view(hidden_shape),
        position_embeddings,
    )
    query_states, key_states = query_states.transpose(1, 2), key_states.transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    gate_states = self.gate_proj(hidden_states)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, muse_glimmer_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling * self.qk_scale_factor,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = gated_sigmoid_mul(attn_output, gate_states)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    def _attn_block(inp: torch.Tensor) -> torch.Tensor:
        normed = self.input_layernorm(inp)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        return centered_rms_norm_residual_add(
            attn_out, inp, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
        )

    hidden_states = run_attn_block_with_selective_gc(self, hidden_states, _attn_block)
    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    return centered_rms_norm_residual_add(
        hidden_states, residual, self.post_feedforward_layernorm.weight, self.post_feedforward_layernorm.eps
    )


def apply_muse_glimmer_patches() -> None:
    """Install fused CUDA kernels on Muse Glimmer's modeling classes. Idempotent."""
    if muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm.forward is _centered_rms_norm_forward:
        return
    verify_upstream_parameters(
        muse_glimmer_modeling.MuseGlimmerTextAttention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    verify_upstream_parameters(
        muse_glimmer_modeling.MuseGlimmerTextDecoderLayer.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "_decoder_layer_forward",
    )
    patch_layer_forward(muse_glimmer_modeling.MuseGlimmerRMSNorm, _rms_norm_forward)
    patch_layer_forward(muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm, _centered_rms_norm_forward)
    patch_layer_forward(muse_glimmer_modeling.MuseGlimmerTextMLP, _mlp_forward)
    muse_glimmer_modeling.apply_rotary_pos_emb = _apply_rotary_pos_emb
    patch_layer_forward(muse_glimmer_modeling.MuseGlimmerTextAttention, _attention_forward)
    muse_glimmer_modeling.MuseGlimmerTextDecoderLayer._halo_supports_attn_only_gc = True
    patch_layer_forward(muse_glimmer_modeling.MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
