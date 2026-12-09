"""Memory-aware selective activation checkpointing: calibrates per-layer-call full and MLP activation bytes and
recompute times on step 2, then picks a three-tier suffix plan (full-ckpt -> sublayer-ckpt -> full-unckpt) keeping the
higher compute-per-byte sub-layer uncheckpointed, with closed-loop verification across gradient-accumulation windows."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Iterator

import torch

from halo.env import env_flag, env_positive_float
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Off unless HALO_SELECTIVE_GC=1: Halo ships gradient_checkpointing_plan: auto for lighter checkpointing.
_SELECTIVE_GC_ENABLED = env_flag("HALO_SELECTIVE_GC", False)
_DEFAULT_MEM_FRACTION = env_positive_float("HALO_SELECTIVE_GC_MEM_FRACTION", 0.85)
_MIN_FREE_BYTES = 6 * 1024**3
_MIN_FREE_FRACTION = 0.10
_PADDING_FACTOR = 1.12
_HARD_LIMIT_FRACTION = 0.88
_BACKOFF_TRIGGER_FRACTION = 0.91

_local = threading.local()


def selective_gc_enabled() -> bool:
    return _SELECTIVE_GC_ENABLED


def active_selective_gc() -> SelectiveGCController | None:
    return getattr(_local, "controller", None)


def active_mlp_calibration() -> tuple[SelectiveGCController, int, torch.device] | None:
    return getattr(_local, "calibrating_mlp", None)


def active_mlp_checkpoint_func() -> Callable | None:
    return getattr(_local, "mlp_gc_func", None)


def active_attn_checkpoint_func() -> Callable | None:
    return getattr(_local, "attn_gc_func", None)


@contextlib.contextmanager
def clear_mlp_checkpoint_scope() -> Iterator[None]:
    """Suppress an active sub-layer MLP checkpoint hook while executing the inner checkpointed MLP call."""
    prev = getattr(_local, "mlp_gc_func", None)
    _local.mlp_gc_func = None
    try:
        yield
    finally:
        _local.mlp_gc_func = prev


@contextlib.contextmanager
def clear_attn_checkpoint_scope() -> Iterator[None]:
    """Suppress an active sub-layer attention checkpoint hook while executing the inner checkpointed attention call."""
    prev = getattr(_local, "attn_gc_func", None)
    _local.attn_gc_func = None
    try:
        yield
    finally:
        _local.attn_gc_func = prev


def _try_record_cuda_event(device: torch.device) -> torch.cuda.Event | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _peak_memory_bytes(device: torch.device) -> int:
    """Worst of allocated and reserved peak VRAM so caching-allocator overhead cannot push the step into OOM."""
    return max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))


def _choose_suffix_skip_count(recompute_bytes: list[int], headroom: int) -> int:
    """Largest suffix of layer calls whose padded activation memory fits within ``headroom``. Uncheckpointing a suffix
    ensures backward frees all uncheckpointed activations before the first checkpointed layer recomputes."""
    if headroom <= 0 or not recompute_bytes:
        return 0
    used = 0.0
    skip = 0
    for size in reversed(recompute_bytes):
        padded = size * _PADDING_FACTOR
        if used + padded > headroom:
            break
        used += padded
        skip += 1
    return skip


def _sublayer_stage_costs(
    full_bytes: list[int],
    mlp_bytes: list[int],
    sublayer_mode: str,
    attn_bytes: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Per-layer ``(stage1_costs, stage2_extra_costs)`` for ``sublayer_mode`` (``"mlp_only"`` keeps attention and
    checkpoints MLP; ``"attn_only"`` keeps non-attention norms+MLP and checkpoints attention)."""
    stage1: list[int] = []
    stage2: list[int] = []
    for idx, (full, mlp) in enumerate(zip(full_bytes, mlp_bytes, strict=True)):
        if mlp <= 0:
            stage1.append(full)
            stage2.append(0)
        elif sublayer_mode == "attn_only":
            attn = attn_bytes[idx] if (attn_bytes is not None and idx < len(attn_bytes)) else 0
            # Include layernorms/residuals outside ``self.mlp`` whenever attention calibration bytes were recorded.
            keep_cost = min(full, max(mlp, full - attn)) if attn > 0 else mlp
            stage1.append(keep_cost)
            stage2.append(max(0, full - keep_cost))
        else:
            stage1.append(max(0, full - mlp))
            stage2.append(mlp)
    return stage1, stage2


def _choose_layer_tiers(
    full_bytes: list[int],
    mlp_bytes: list[int],
    headroom: int,
    *,
    sublayer_mode: str = "mlp_only",
    attn_bytes: list[int] | None = None,
) -> tuple[int, int]:
    """Choose ``(middle_skip, full_skip)`` with ``0 <= full_skip <= middle_skip <= len(full_bytes)``.

    Stage 1 keeps the preferred sub-layer uncheckpointed on the largest suffix fitting in ``headroom``; Stage 2
    promotes the largest suffix of those calls to full-uncheckpointed with remaining room. Falls back to two-tier
    suffix skipping (``middle_skip == full_skip``) when no layer recorded MLP calibration bytes.
    """
    n = len(full_bytes)
    if headroom <= 0 or n == 0:
        return 0, 0
    if len(mlp_bytes) != n or not any(m > 0 for m in mlp_bytes):
        k = _choose_suffix_skip_count(full_bytes, headroom)
        return k, k

    stage1_costs, stage2_costs = _sublayer_stage_costs(full_bytes, mlp_bytes, sublayer_mode, attn_bytes=attn_bytes)
    used = 0.0
    middle_skip = 0
    for cost in reversed(stage1_costs):
        padded = cost * _PADDING_FACTOR
        if used + padded > headroom:
            break
        used += padded
        middle_skip += 1

    rem = headroom - used
    used_extra = 0.0
    full_skip = 0
    for idx in range(n - 1, n - middle_skip - 1, -1):
        extra = stage2_costs[idx] * _PADDING_FACTOR
        if used_extra + extra > rem:
            break
        used_extra += extra
        full_skip += 1
    return middle_skip, full_skip


class SelectiveGCController:
    """Tracks per-step checkpointed layer calls, calibrates full and MLP activation memory and recompute times across
    step 2's gradient-accumulation window, and selects three-tier checkpointing from step 3 onward."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        mem_fraction: float = _DEFAULT_MEM_FRACTION,
        sync_min: Callable[[int, torch.device], int] | None = None,
    ):
        self._enabled = enabled and _SELECTIVE_GC_ENABLED
        self._mem_fraction = min(max(mem_fraction, 0.50), 0.92)
        self._sync_min = sync_min
        self._state = "pending" if self._enabled else "disabled"
        self._mode = "idle"
        self._call_idx = 0
        self._total_calls = 0
        self._middle_skip = 0
        self._full_skip = 0
        self._sublayer_mode = "mlp_only"
        self._calibrated_tokens = 0
        self._calibrated_seq_len = 0
        self._calibrated_sizes: list[int] = []
        self._calibrated_mlp_sizes: list[int] = []
        self._calibrated_attn_sizes: list[int] = []
        self._base_peak = 0
        self._target_peak = 0
        self._hard_limit = 0
        self._device = torch.device("cpu")
        self._recompute_bytes: dict[int, int] = {}
        self._mlp_recompute_bytes: dict[int, int] = {}
        self._attn_recompute_bytes: dict[int, int] = {}
        self._recompute_ms: dict[int, float] = {}
        self._mlp_recompute_ms: dict[int, float] = {}
        self._layer_events: dict[int, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self._mlp_events: dict[int, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self._attn_only_capable: set[int] = set()
        self._cal_attn_ms = 0.0
        self._cal_mlp_ms = 0.0
        self._window_step: int | None = None
        self._window_state = self._state
        self._window_calibrated_calls: int | None = None
        self._window_calls_consistent = True
        self._window_did_skip = False
        self._microbatch_idx = 0
        self._did_skip_in_step = False

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def skip_count(self) -> int:
        return self._full_skip

    @property
    def attn_skip_count(self) -> int:
        return self._middle_skip

    @property
    def sublayer_skip_count(self) -> int:
        return max(0, self._middle_skip - self._full_skip)

    @property
    def sublayer_mode(self) -> str:
        return self._sublayer_mode

    @property
    def total_calls(self) -> int:
        return self._total_calls

    @property
    def microbatch_idx(self) -> int:
        return self._microbatch_idx

    @property
    def did_skip_in_step(self) -> bool:
        return self._did_skip_in_step

    def disable_on_oom(self) -> None:
        """Permanently revert to full checkpointing after an OOM during a selectively-uncheckpointed step."""
        self._state = "disabled"
        self._mode = "idle"
        self._middle_skip = 0
        self._full_skip = 0
        self._window_step = None
        self._did_skip_in_step = False

    def next_call_index(self) -> int:
        idx = self._call_idx
        self._call_idx = idx + 1
        return idx

    def record_recompute_bytes(self, call_idx: int, nbytes: int) -> None:
        self._recompute_bytes[call_idx] = max(nbytes, self._recompute_bytes.get(call_idx, 0))

    def record_mlp_recompute_bytes(self, call_idx: int, nbytes: int) -> None:
        self._mlp_recompute_bytes[call_idx] = max(nbytes, self._mlp_recompute_bytes.get(call_idx, 0))

    def record_attn_recompute_bytes(self, call_idx: int, nbytes: int) -> None:
        self._attn_recompute_bytes[call_idx] = max(nbytes, self._attn_recompute_bytes.get(call_idx, 0))

    def record_recompute_time_ms(self, call_idx: int, elapsed_ms: float) -> None:
        self._recompute_ms[call_idx] = self._recompute_ms.get(call_idx, 0.0) + max(0.0, elapsed_ms)

    def record_mlp_recompute_time_ms(self, call_idx: int, elapsed_ms: float) -> None:
        self._mlp_recompute_ms[call_idx] = self._mlp_recompute_ms.get(call_idx, 0.0) + max(0.0, elapsed_ms)

    def record_mlp_recompute_events(
        self, call_idx: int, start: torch.cuda.Event | None, end: torch.cuda.Event | None
    ) -> None:
        if start is not None and end is not None:
            self._mlp_events.setdefault(call_idx, []).append((start, end))

    def mark_attn_only_capable(self, call_idx: int) -> None:
        self._attn_only_capable.add(call_idx)

    @contextlib.contextmanager
    def mlp_checkpoint_scope(self, gc_func: Callable) -> Iterator[None]:
        """Bind the enclosing layer's checkpoint callable so an instrumented MLP checkpoints itself alone."""
        prev = getattr(_local, "mlp_gc_func", None)
        _local.mlp_gc_func = gc_func
        try:
            yield
        finally:
            _local.mlp_gc_func = prev

    @contextlib.contextmanager
    def attn_checkpoint_scope(self, gc_func: Callable) -> Iterator[None]:
        """Bind the enclosing layer's checkpoint callable so an instrumented attention block checkpoints itself alone."""
        prev = getattr(_local, "attn_gc_func", None)
        _local.attn_gc_func = gc_func
        try:
            yield
        finally:
            _local.attn_gc_func = prev

    def layer_tier(self, call_idx: int) -> str:
        """Return ``"full_unckpt"``, ``"mlp_only"``, ``"attn_only"``, or ``"full_ckpt"`` for ``call_idx``."""
        if self._mode != "active" or self._middle_skip <= 0 or call_idx < self._total_calls - self._middle_skip:
            return "full_ckpt"
        if (
            self._hard_limit > 0
            and self._device.type == "cuda"
            and torch.cuda.memory_allocated(self._device) >= self._hard_limit
        ):
            return "full_ckpt"
        if call_idx >= self._total_calls - self._full_skip:
            self._did_skip_in_step = True
            self._window_did_skip = True
            return "full_unckpt"
        if call_idx < len(self._calibrated_mlp_sizes) and self._calibrated_mlp_sizes[call_idx] > 0:
            if self._sublayer_mode == "attn_only":
                if call_idx in self._attn_only_capable:
                    self._did_skip_in_step = True
                    self._window_did_skip = True
                    return "attn_only"
                return "full_ckpt"
            self._did_skip_in_step = True
            self._window_did_skip = True
            return "mlp_only"
        return "full_ckpt"

    def should_skip_call(self, call_idx: int) -> bool:
        return self.layer_tier(call_idx) == "full_unckpt"

    def wrap_for_calibration(
        self,
        orig_gc_func: Callable,
        call_idx: int,
        in_backward_fn: Callable[[], bool],
        device: torch.device,
        *,
        supports_attn_only: bool = False,
    ) -> Callable:
        """Wrap one layer call's checkpoint function during calibration to record full and MLP recompute bytes/times."""
        if supports_attn_only:
            self.mark_attn_only_capable(call_idx)

        def measuring_gc_func(fn: Callable, *args, **kwargs):
            def wrapped_fn(*f_args, **f_kwargs):
                if in_backward_fn():
                    mem_before = torch.cuda.memory_allocated(device)
                    start_ev = _try_record_cuda_event(device)
                    # Set on the autograd thread executing recompute so nested MLP hooks see this call's context.
                    prev_cal = getattr(_local, "calibrating_mlp", None)
                    _local.calibrating_mlp = (self, call_idx, device)
                    # Non-reentrant recompute stops early by raising once it holds every saved tensor, so the
                    # delta is read on the way out either way.
                    try:
                        return fn(*f_args, **f_kwargs)
                    finally:
                        _local.calibrating_mlp = prev_cal
                        end_ev = _try_record_cuda_event(device)
                        if start_ev is not None and end_ev is not None:
                            self._layer_events.setdefault(call_idx, []).append((start_ev, end_ev))
                        mem_after = torch.cuda.memory_allocated(device)
                        self.record_recompute_bytes(call_idx, max(0, mem_after - mem_before))
                return fn(*f_args, **f_kwargs)

            return orig_gc_func(wrapped_fn, *args, **kwargs)

        return measuring_gc_func

    def _sync(self, value: int, device: torch.device) -> int:
        return self._sync_min(value, device) if self._sync_min is not None else value

    def _has_mlp_tiers(self) -> bool:
        return any(m > 0 for m in self._calibrated_mlp_sizes)

    def _plan_bytes(self, middle_skip: int, full_skip: int) -> int:
        n = self._total_calls
        if not self._has_mlp_tiers():
            return sum(self._calibrated_sizes[n - full_skip : n])
        stage1, stage2 = _sublayer_stage_costs(
            self._calibrated_sizes,
            self._calibrated_mlp_sizes,
            self._sublayer_mode,
            attn_bytes=self._calibrated_attn_sizes,
        )
        total = 0
        for idx in range(n - middle_skip, n):
            total += stage1[idx] + (stage2[idx] if idx >= n - full_skip else 0)
        return total

    def _resolve_recompute_times(self, device: torch.device) -> tuple[float, float]:
        """Sum calibrated attention and MLP recompute durations in milliseconds (0, 0 when timing unavailable)."""
        if (self._layer_events or self._mlp_events) and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            for idx, pairs in self._layer_events.items():
                for start_ev, end_ev in pairs:
                    self.record_recompute_time_ms(idx, start_ev.elapsed_time(end_ev))
            for idx, pairs in self._mlp_events.items():
                for start_ev, end_ev in pairs:
                    self.record_mlp_recompute_time_ms(idx, start_ev.elapsed_time(end_ev))
        self._layer_events.clear()
        self._mlp_events.clear()
        total_full_ms = sum(self._recompute_ms.values())
        total_mlp_ms = sum(self._mlp_recompute_ms.values())
        total_attn_ms = max(0.0, total_full_ms - total_mlp_ms)
        return total_attn_ms, total_mlp_ms

    def _finish_calibration(self, device: torch.device) -> None:
        self._total_calls = self._window_calibrated_calls or 0
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        min_free = max(_MIN_FREE_BYTES, int(total_bytes * _MIN_FREE_FRACTION))
        self._target_peak = min(int(total_bytes * self._mem_fraction), max(0, total_bytes - min_free))
        self._hard_limit = int(total_bytes * _HARD_LIMIT_FRACTION)
        self._base_peak = _peak_memory_bytes(device)
        fallback = max(self._recompute_bytes.values(), default=0)
        self._cal_attn_ms, self._cal_mlp_ms = self._resolve_recompute_times(device)
        valid = (
            self._window_calls_consistent
            and self._total_calls > 0
            and self._calibrated_tokens > 0
            and self._calibrated_seq_len > 0
            and fallback > 0
        )
        local_mode = 0
        if valid:
            self._calibrated_sizes = [self._recompute_bytes.get(i, fallback) for i in range(self._total_calls)]
            has_mlp = any(v > 0 for v in self._mlp_recompute_bytes.values())
            self._calibrated_mlp_sizes = (
                [min(self._mlp_recompute_bytes.get(i, 0), self._calibrated_sizes[i]) for i in range(self._total_calls)]
                if has_mlp
                else [0] * self._total_calls
            )
            has_attn = any(v > 0 for v in self._attn_recompute_bytes.values())
            self._calibrated_attn_sizes = (
                [
                    min(self._attn_recompute_bytes.get(i, 0), self._calibrated_sizes[i])
                    for i in range(self._total_calls)
                ]
                if has_attn
                else [0] * self._total_calls
            )
            if has_mlp:
                mlp_indices = [i for i in range(self._total_calls) if self._calibrated_mlp_sizes[i] > 0]
                all_attn_capable = bool(mlp_indices) and all(i in self._attn_only_capable for i in mlp_indices)
                non_attn_costs, _ = _sublayer_stage_costs(
                    self._calibrated_sizes,
                    self._calibrated_mlp_sizes,
                    "attn_only",
                    attn_bytes=self._calibrated_attn_sizes,
                )
                total_non_attn_bytes = sum(non_attn_costs[i] for i in mlp_indices)
                total_non_mlp_bytes = max(
                    1, sum(self._calibrated_sizes[i] - self._calibrated_mlp_sizes[i] for i in mlp_indices)
                )
                if (
                    all_attn_capable
                    and self._cal_mlp_ms > 0.0
                    and self._cal_attn_ms > 0.0
                    and (self._cal_mlp_ms / max(total_non_attn_bytes, 1)) > (self._cal_attn_ms / total_non_mlp_bytes)
                ):
                    local_mode = 1
        # Unconditional collectives so every rank stays in lockstep on mode and counts.
        synced_mode = self._sync(local_mode, device)
        self._sublayer_mode = "attn_only" if synced_mode == 1 else "mlp_only"
        if not valid:
            local_middle, local_full = -1, -1
        else:
            headroom = max(0, self._target_peak - self._base_peak)
            local_middle, local_full = _choose_layer_tiers(
                self._calibrated_sizes,
                self._calibrated_mlp_sizes,
                headroom,
                sublayer_mode=self._sublayer_mode,
                attn_bytes=self._calibrated_attn_sizes,
            )
        synced_middle = self._sync(local_middle, device)
        synced_full = self._sync(local_full, device)
        if synced_middle < 0 or synced_full < 0:
            self._middle_skip = 0
            self._full_skip = 0
            self._state = "disabled"
        elif synced_middle == 0:
            self._middle_skip = 0
            self._full_skip = 0
            self._state = "locked"
            self._log_locked(self._base_peak, total_bytes)
        else:
            self._middle_skip = synced_middle
            self._full_skip = min(synced_full, synced_middle)
            self._state = "verify_step3"

    def _finish_verify(self, device: torch.device, *, allow_refine: bool) -> None:
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        peak = _peak_memory_bytes(device)
        backoff_limit = int(total_bytes * _BACKOFF_TRIGGER_FRACTION)
        proposed_middle, proposed_full = self._middle_skip, self._full_skip
        has_mlp = self._has_mlp_tiers()
        if peak > backoff_limit:
            if has_mlp and self._full_skip > 0:
                # Shed the lower compute-per-byte sub-layer first so the higher-value sub-layer stays uncheckpointed.
                proposed_full = max(0, int(self._full_skip * 0.5))
            elif has_mlp:
                backed_off = max(0, int(self._middle_skip * 0.75))
                if backed_off == self._middle_skip and self._middle_skip > 0:
                    backed_off = self._middle_skip - 1
                proposed_middle = backed_off
                proposed_full = min(proposed_full, proposed_middle)
            else:
                backed_off = max(0, int(self._full_skip * 0.75))
                if backed_off == self._full_skip and self._full_skip > 0:
                    backed_off = self._full_skip - 1
                proposed_middle = proposed_full = backed_off
        elif allow_refine and self._window_did_skip and self._full_skip < self._total_calls:
            extra_room = self._target_peak - peak
            if extra_room > 0:
                predicted = self._plan_bytes(self._middle_skip, self._full_skip)
                delta = peak - self._base_peak
                scale = max(1.0, delta / predicted) if (delta > 0 and predicted > 0) else 1.0
                effective_extra = int(extra_room / scale)
                if has_mlp:
                    stage1, stage2 = _sublayer_stage_costs(
                        self._calibrated_sizes,
                        self._calibrated_mlp_sizes,
                        self._sublayer_mode,
                        attn_bytes=self._calibrated_attn_sizes,
                    )
                    if self._middle_skip < self._total_calls:
                        remaining = stage1[: self._total_calls - self._middle_skip]
                        add = _choose_suffix_skip_count(remaining, effective_extra)
                        cap = max(1, self._middle_skip // 4) if delta <= 0 else self._middle_skip
                        actual_add = min(add, cap)
                        proposed_middle = min(self._total_calls, self._middle_skip + actual_add)
                        if proposed_middle == self._total_calls and self._full_skip < self._total_calls:
                            spent = (
                                sum(remaining[len(remaining) - actual_add :]) * _PADDING_FACTOR
                                if actual_add > 0
                                else 0.0
                            )
                            leftover = max(0, int(effective_extra - spent))
                            if leftover > 0:
                                rem_stage2 = stage2[: self._total_calls - self._full_skip]
                                add_full = _choose_suffix_skip_count(rem_stage2, leftover)
                                proposed_full = min(self._total_calls, self._full_skip + min(add_full, cap))
                    elif self._full_skip < self._middle_skip:
                        remaining = stage2[self._total_calls - self._middle_skip : self._total_calls - self._full_skip]
                        add = _choose_suffix_skip_count(remaining, effective_extra)
                        cap = max(1, self._middle_skip // 4) if delta <= 0 else self._middle_skip
                        proposed_full = min(self._middle_skip, self._full_skip + min(add, cap))
                else:
                    remaining = self._calibrated_sizes[: self._total_calls - self._full_skip]
                    add = _choose_suffix_skip_count(remaining, effective_extra)
                    cap = max(1, self._full_skip // 4) if delta <= 0 else self._full_skip
                    proposed_middle = proposed_full = min(self._total_calls, self._full_skip + min(add, cap))
        # Every rank participates unconditionally and observes the same pair, keeping states identical.
        old_pair = (self._middle_skip, self._full_skip)
        new_middle = max(0, self._sync(proposed_middle, device))
        new_full = min(max(0, self._sync(proposed_full, device)), new_middle)
        self._middle_skip = new_middle
        self._full_skip = new_full
        if allow_refine and (new_middle, new_full) != old_pair and new_middle > 0:
            self._state = "verify_step4"
            return
        self._state = "locked"
        self._log_locked(peak, total_bytes)

    def _log_locked(self, peak_bytes: int, total_bytes: int) -> None:
        if is_global_main_process():
            gib = 1024**3
            sublayer_count = self.sublayer_skip_count
            if sublayer_count > 0:
                label = "attn-only-ckpt" if self._sublayer_mode == "attn_only" else "mlp-only-ckpt"
                timing = (
                    f" [mlp {self._cal_mlp_ms:.1f}ms, attn {self._cal_attn_ms:.1f}ms]"
                    if (self._cal_mlp_ms > 0 or self._cal_attn_ms > 0)
                    else ""
                )
                logger.info(
                    f"Selective gradient checkpointing: {self._full_skip} full-skip, {sublayer_count} {label} "
                    f"of {self._total_calls} layer calls{timing} (peak {peak_bytes / gib:.1f} / "
                    f"{total_bytes / gib:.1f} GiB)"
                )
            else:
                logger.info(
                    f"Selective gradient checkpointing: skipping checkpoint on {self._full_skip}/{self._total_calls} "
                    f"layer calls (peak {peak_bytes / gib:.1f} / {total_bytes / gib:.1f} GiB)"
                )

    @contextlib.contextmanager
    def step(
        self,
        global_step: int,
        tokens: int,
        device: torch.device,
        *,
        sync_gradients: bool = True,
        seq_len: int | None = None,
    ) -> Iterator[None]:
        """Scope one micro-batch ``training_step``. Step 0 stays untouched (optimizer states not yet allocated); step 1
        calibrates across its full gradient-accumulation window; step 2+ activates the safe tier plan only when both
        ``tokens`` and ``seq_len`` stay within their calibrated ceilings."""
        self._did_skip_in_step = False
        if self._state == "disabled" or global_step < 1 or device.type != "cuda":
            yield
            return
        eff_seq_len = tokens if seq_len is None else seq_len
        prev = getattr(_local, "controller", None)
        if self._window_step != global_step:
            self._window_step = global_step
            self._window_state = self._state
            self._microbatch_idx = 0
            self._window_calls_consistent = True
            self._window_calibrated_calls = None
            self._window_did_skip = False
            if self._window_state == "pending":
                self._calibrated_tokens = 0
                self._calibrated_seq_len = 0
                self._recompute_bytes.clear()
                self._mlp_recompute_bytes.clear()
                self._attn_recompute_bytes.clear()
                self._recompute_ms.clear()
                self._mlp_recompute_ms.clear()
                self._layer_events.clear()
                self._mlp_events.clear()
                self._attn_only_capable.clear()
                torch.cuda.reset_peak_memory_stats(device)
            elif self._window_state in ("verify_step3", "verify_step4"):
                torch.cuda.reset_peak_memory_stats(device)
        else:
            self._microbatch_idx += 1

        self._call_idx = 0
        if self._window_state == "pending":
            self._mode = "calibrate"
            if tokens <= 0 or eff_seq_len <= 0:
                self._window_calls_consistent = False
            else:
                self._calibrated_tokens = max(self._calibrated_tokens, tokens)
                self._calibrated_seq_len = max(self._calibrated_seq_len, eff_seq_len)
        elif (
            0 < tokens <= self._calibrated_tokens
            and 0 < eff_seq_len <= self._calibrated_seq_len
            and self._middle_skip > 0
        ):
            self._mode = "active"
        else:
            self._mode = "idle"
        _local.controller = self
        self._device = device
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            _local.controller = prev
            mode = self._mode
            self._mode = "idle"
            if succeeded:
                if mode == "calibrate":
                    if self._window_calibrated_calls is None:
                        self._window_calibrated_calls = self._call_idx
                    elif self._call_idx != self._window_calibrated_calls:
                        self._window_calls_consistent = False
                if sync_gradients:
                    window_state = self._window_state
                    self._window_step = None
                    if window_state == "pending":
                        self._finish_calibration(device)
                    elif window_state == "verify_step3":
                        self._finish_verify(device, allow_refine=True)
                    elif window_state == "verify_step4":
                        self._finish_verify(device, allow_refine=False)
