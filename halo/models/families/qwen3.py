"""Fused CUDA forward patches for dense Qwen3 when Liger is off: Liger in-place RMSNorm, fused GLU MLP, and fused
RoPE."""

from __future__ import annotations

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.rope import LigerRopeFunction

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward

_GLU_MUL_ATTR = "_halo_qwen3_glu_mul"
_UPSTREAM_RMS_NORM_FORWARD = qwen3_modeling.Qwen3RMSNorm.forward
_UPSTREAM_MLP_FORWARD = qwen3_modeling.Qwen3MLP.forward
_UPSTREAM_APPLY_ROPE = qwen3_modeling.apply_rotary_pos_emb


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda:
        return LigerRMSNormFunction.apply(
            hidden_states, self.weight, self.variance_epsilon, 0.0, "llama", True, None
        )
    return _UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    glu = getattr(self, _GLU_MUL_ATTR, None)
    if glu is None:
        glu = resolve_fused_glu_mul(getattr(self, "act_fn", None))
        setattr(self, _GLU_MUL_ATTR, glu or False)
    if glu and x.is_cuda:
        return self.down_proj(glu(self.gate_proj(x), self.up_proj(x)))
    return _UPSTREAM_MLP_FORWARD(self, x)


def _apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    if q.is_cuda:
        return LigerRopeFunction.apply(q, k, cos, sin, position_ids, unsqueeze_dim)
    return _UPSTREAM_APPLY_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)


def apply_qwen3_patches() -> None:
    """Install fused CUDA RMSNorm, GLU MLP, and RoPE on ``modeling_qwen3`` (no-op if Liger replaced them).
    Idempotent."""
    if qwen3_modeling.Qwen3RMSNorm.forward is _UPSTREAM_RMS_NORM_FORWARD:
        patch_layer_forward(qwen3_modeling.Qwen3RMSNorm, _rms_norm_forward)
    if qwen3_modeling.Qwen3MLP.forward is _UPSTREAM_MLP_FORWARD:
        patch_layer_forward(qwen3_modeling.Qwen3MLP, _mlp_forward)
    if qwen3_modeling.apply_rotary_pos_emb is _UPSTREAM_APPLY_ROPE:
        qwen3_modeling.apply_rotary_pos_emb = _apply_rotary_pos_emb
