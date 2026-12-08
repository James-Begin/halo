"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Callable, Iterator
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
_FUSED_SFT_HEAD_ENABLED = env_flag("HALO_FUSED_HEAD_LOSS", True)
# Cap transient [chunk_rows, vocab] logits to ~1 GiB in bf16 (512M elements), keeping cuBLAS GEMMs large without
# materializing full [B*S, V] logits at long sequence lengths.
_HEAD_CHUNK_LOGIT_ELEMS = 512 * 1024 * 1024
_fused_sft_head_state = threading.local()
_LOSS_ONLY_KWARGS = frozenset(
    {
        "labels",
        "shift_labels",
        "num_items_in_batch",
        "logits_to_keep",
        "skip_logits",
        "return_token_accuracy",
        "use_token_scaling",
    }
)


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
    accum_dtype: torch.dtype | None = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=accum_dtype,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score


def fused_sft_head_enabled() -> bool:
    return _FUSED_SFT_HEAD_ENABLED


def _is_fused_sft_head_active() -> bool:
    return bool(getattr(_fused_sft_head_state, "active", False))


@contextlib.contextmanager
def fused_sft_head_scope() -> Iterator[None]:
    """Activate the installed fused SFT head forward for one ``Trainer.compute_loss`` call."""
    prev = getattr(_fused_sft_head_state, "active", False)
    _fused_sft_head_state.active = True
    try:
        yield
    finally:
        _fused_sft_head_state.active = prev


class _ChunkedFusedHeadCE(torch.autograd.Function):
    """Big-chunk fused linear cross-entropy over valid SFT tokens: uses Liger's in-place Triton CE per ``<=1 GiB``
    logit chunk so ``lm_head.weight`` is read once per chunk instead of dozens of tiny FLCE tiles."""

    @staticmethod
    def forward(
        ctx,
        fused_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        softcap: float | None,
        need_dx: bool,
        need_dw: bool,
        need_db: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows = fused_hidden.shape[0]
        vocab = weight.shape[0]
        chunk_rows = min(n_rows, max(256, _HEAD_CHUNK_LOGIT_ELEMS // max(vocab, 1)))

        w_det = weight.detach()
        b_det = None if bias is None else bias.detach()
        # Per-token reduction summed in fp32 avoids bf16 rounding on large chunk sums (e.g. >10k loss sum).
        ce_fn = LigerCrossEntropyLoss(
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="none",
            softcap=softcap,
            return_token_accuracy=True,
        )

        dx = torch.empty_like(fused_hidden) if need_dx else None
        dw: torch.Tensor | None = None
        db: torch.Tensor | None = None
        loss_sum = torch.zeros((), device=fused_hidden.device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=fused_hidden.device, dtype=torch.float32)
        need_grad = need_dx or need_dw or need_db

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            h_c = fused_hidden[start:end].detach()
            if h_c.dtype != w_det.dtype:
                h_c = h_c.to(w_det.dtype)
            t_c = targets[start:end]
            if need_grad:
                with torch.enable_grad():
                    logits_c = F.linear(h_c, w_det, b_det)
                    logits_c.requires_grad_(True)
                    out_c = ce_fn(logits_c, t_c)
                    loss_1d, _, token_accuracy, _ = unpack_cross_entropy_result(out_c)
                    loss_c = loss_1d.float().sum()
                    (grad_logits_c,) = torch.autograd.grad(loss_c, logits_c)
            else:
                logits_c = F.linear(h_c, w_det, b_det)
                out_c = ce_fn(logits_c, t_c)
                loss_1d, _, token_accuracy, _ = unpack_cross_entropy_result(out_c)
                loss_c = loss_1d.float().sum()
                grad_logits_c = None
            loss_sum.add_(loss_c.detach())
            if token_accuracy is not None:
                correct_sum.add_(
                    token_accuracy.detach().float().sum()
                    if token_accuracy.ndim > 0
                    else token_accuracy.detach().float() * (end - start)
                )
            if grad_logits_c is not None:
                if need_dx:
                    if dx.dtype == grad_logits_c.dtype:
                        torch.mm(grad_logits_c, w_det, out=dx[start:end])
                    else:
                        dx[start:end].copy_(torch.mm(grad_logits_c, w_det))
                if need_dw:
                    if dw is None:
                        dw = torch.mm(grad_logits_c.t(), h_c)
                    else:
                        dw.addmm_(grad_logits_c.t(), h_c)
                if need_db:
                    chunk_db = grad_logits_c.sum(dim=0)
                    if db is None:
                        db = chunk_db
                    else:
                        db.add_(chunk_db)
            del logits_c, grad_logits_c

        token_accuracy = correct_sum / max(n_rows, 1)
        ctx.save_for_backward(dx, dw, db)
        return loss_sum, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        dx, dw, db = ctx.saved_tensors
        g = grad_loss.detach()
        out_dx = dx * g.to(dx.dtype) if dx is not None else None
        out_dw = dw * g.to(dw.dtype) if dw is not None else None
        out_db = db * g.to(db.dtype) if db is not None else None
        return out_dx, out_dw, out_db, None, None, None, None, None


def fused_sft_head_loss(
    head: nn.Linear,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    *,
    compact_valid: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused linear cross-entropy over shifted SFT hidden states with ``transform`` (softcap, scale, vocab cut),
    ``frozen_head`` when the head takes no grad, and valid-token compaction."""
    if shift_labels is not None:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        targets = shift_labels.reshape(-1)
    else:
        start = hidden_states.size(1) - labels.size(1)
        shift_hidden = hidden_states[:, start:-1, :].reshape(-1, hidden_states.shape[-1])
        targets = labels[:, 1:].reshape(-1)
    frozen_head = not head.weight.requires_grad and (head.bias is None or not head.bias.requires_grad)
    valid_mask = targets != LABEL_IGNORE_INDEX
    if compact_valid:
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            zero = shift_hidden.sum() * 0.0
            return zero.float(), torch.zeros((), device=shift_hidden.device, dtype=torch.float32)
        shift_hidden = shift_hidden.index_select(0, valid_idx)
        targets = targets.index_select(0, valid_idx)
        weight, bias = transform.kept_rows(head.weight, head.bias)
        fused_hidden = transform.scale_hidden(shift_hidden)
        if transform.logit_scale is not None:
            fused_hidden = fused_hidden * transform.logit_scale
        grad_on = torch.is_grad_enabled()
        need_dx = grad_on and fused_hidden.requires_grad
        need_dw = grad_on and (not frozen_head) and weight.requires_grad
        need_db = grad_on and (not frozen_head) and bias is not None and bias.requires_grad
        if need_dx or need_dw or need_db:
            ce_sum, token_accuracy = _ChunkedFusedHeadCE.apply(
                fused_hidden, weight, bias, targets, transform.softcap, need_dx, need_dw, need_db
            )
        else:
            ce_sum, token_accuracy = _ChunkedFusedHeadCE.forward(
                type("_NoCtx", (), {"save_for_backward": staticmethod(lambda *_: None)})(),
                fused_hidden,
                weight,
                bias,
                targets,
                transform.softcap,
                False,
                False,
                False,
            )
        valid_count: torch.Tensor | int = targets.numel()
    else:
        accum_dtype = torch.float32 if frozen_head or head.weight.dtype == torch.float32 else None
        ce_sum, pred_tokens = fused_head_ce_sum(
            head, transform, shift_hidden, targets, frozen_head=frozen_head, accum_dtype=accum_dtype
        )
        valid_count = valid_mask.sum()
        token_accuracy = ((pred_tokens == targets) & valid_mask).sum().float() / valid_count.clamp(min=1)
    denom = num_items_in_batch if num_items_in_batch is not None else valid_count
    if isinstance(denom, torch.Tensor):
        denom = denom.to(device=ce_sum.device, dtype=ce_sum.dtype).clamp(min=1)
    else:
        denom = max(denom, 1)
    return ce_sum / denom, token_accuracy


def install_fused_sft_head(model: nn.Module) -> bool:
    """Wrap ``base_transformers_model(model).forward`` so active :func:`fused_sft_head_scope` calls score through
    :func:`fused_sft_head_loss` without materializing ``[B, S, V]`` logits. Returns False when unsupported."""
    module = base_transformers_model(model)
    if getattr(module.forward, "_halo_fused_sft_head", False):
        return True
    backbone = hidden_state_backbone(module)
    if backbone is None or backbone is module:
        return False
    try:
        bound = fused_head_loss(module)
    except FusedHeadLossUnavailable:
        return False
    head, transform = bound.args
    cache_name = resolve_cache_name(backbone.forward)
    original_forward = module.forward

    def fused_sft_forward(self, *args, **kwargs):
        labels = kwargs.get("labels")
        shift_labels = kwargs.get("shift_labels")
        if (
            not _is_fused_sft_head_active()
            or (labels is None and shift_labels is None)
            or not head.weight.is_cuda
            or kwargs.get("logits_to_keep", 0) != 0
        ):
            return original_forward(*args, **kwargs)
        num_items_in_batch = kwargs.get("num_items_in_batch")
        backbone_kwargs = {k: v for k, v in kwargs.items() if k not in _LOSS_ONLY_KWARGS}
        outputs = backbone(*args, **backbone_kwargs)
        loss, token_accuracy = fused_sft_head_loss(
            head, transform, outputs.last_hidden_state, labels, shift_labels, num_items_in_batch
        )
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=getattr(outputs, cache_name, None),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    fused_sft_forward._halo_fused_sft_head = True
    module.forward = MethodType(fused_sft_forward, module)
    return True
