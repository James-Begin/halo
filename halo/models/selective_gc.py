"""Memory-aware selective activation checkpointing: calibrates per-layer-call recompute activation bytes on step 2 under
full checkpointing, then skips checkpointing on the largest suffix of layer calls (standard or looped) that fits within
a safe fraction of device VRAM, with closed-loop peak verification across full gradient-accumulation windows."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Iterator

import torch

from halo.env import env_flag, env_positive_float
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SELECTIVE_GC_ENABLED = env_flag("HALO_SELECTIVE_GC", True)
_DEFAULT_MEM_FRACTION = env_positive_float("HALO_SELECTIVE_GC_MEM_FRACTION", 0.85)
_MIN_FREE_BYTES = 6 * 1024**3
_PADDING_FACTOR = 1.08
_BACKOFF_TRIGGER_FRACTION = 0.91

_local = threading.local()


def selective_gc_enabled() -> bool:
    return _SELECTIVE_GC_ENABLED


def active_selective_gc() -> SelectiveGCController | None:
    return getattr(_local, "controller", None)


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


class SelectiveGCController:
    """Tracks per-step checkpointed layer calls, calibrates activation memory across step 2's full gradient-accumulation
    window, and selectively skips checkpointing on a safe suffix of layer calls from step 3 onward."""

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
        self._skip_count = 0
        self._calibrated_tokens = 0
        self._calibrated_sizes: list[int] = []
        self._base_peak = 0
        self._target_peak = 0
        self._hard_limit = 0
        self._device = torch.device("cpu")
        self._recompute_bytes: dict[int, int] = {}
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
        return self._skip_count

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
        self._skip_count = 0
        self._window_step = None
        self._did_skip_in_step = False

    def next_call_index(self) -> int:
        idx = self._call_idx
        self._call_idx = idx + 1
        return idx

    def record_recompute_bytes(self, call_idx: int, nbytes: int) -> None:
        self._recompute_bytes[call_idx] = max(nbytes, self._recompute_bytes.get(call_idx, 0))

    def should_skip_call(self, call_idx: int) -> bool:
        if self._mode != "active" or self._skip_count <= 0 or call_idx < self._total_calls - self._skip_count:
            return False
        if (
            self._hard_limit > 0
            and self._device.type == "cuda"
            and torch.cuda.memory_allocated(self._device) >= self._hard_limit
        ):
            return False
        self._did_skip_in_step = True
        self._window_did_skip = True
        return True

    def wrap_for_calibration(
        self, orig_gc_func: Callable, call_idx: int, in_backward_fn: Callable[[], bool], device: torch.device
    ) -> Callable:
        """Wrap one layer call's checkpoint function during calibration to record its recompute activation delta."""

        def measuring_gc_func(fn: Callable, *args, **kwargs):
            def wrapped_fn(*f_args, **f_kwargs):
                if in_backward_fn():
                    mem_before = torch.cuda.memory_allocated(device)
                    # Non-reentrant recompute stops early by raising once it holds every saved tensor, so the
                    # delta is read on the way out either way.
                    try:
                        return fn(*f_args, **f_kwargs)
                    finally:
                        mem_after = torch.cuda.memory_allocated(device)
                        self.record_recompute_bytes(call_idx, max(0, mem_after - mem_before))
                return fn(*f_args, **f_kwargs)

            return orig_gc_func(wrapped_fn, *args, **kwargs)

        return measuring_gc_func

    def _sync(self, value: int, device: torch.device) -> int:
        return self._sync_min(value, device) if self._sync_min is not None else value

    def _finish_calibration(self, device: torch.device) -> None:
        self._total_calls = self._window_calibrated_calls or 0
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        self._target_peak = min(int(total_bytes * self._mem_fraction), max(0, total_bytes - _MIN_FREE_BYTES))
        self._hard_limit = int(total_bytes * _BACKOFF_TRIGGER_FRACTION)
        self._base_peak = _peak_memory_bytes(device)
        fallback = max(self._recompute_bytes.values(), default=0)
        if not self._window_calls_consistent or self._total_calls == 0 or self._calibrated_tokens <= 0 or fallback <= 0:
            local_skip = -1
        else:
            self._calibrated_sizes = [self._recompute_bytes.get(i, fallback) for i in range(self._total_calls)]
            headroom = max(0, self._target_peak - self._base_peak)
            local_skip = _choose_suffix_skip_count(self._calibrated_sizes, headroom)
        # Unconditional collective so every rank stays in lockstep on the state machine.
        synced = self._sync(local_skip, device)
        if synced < 0:
            self._skip_count = 0
            self._state = "disabled"
        elif synced == 0:
            self._skip_count = 0
            self._state = "locked"
            self._log_locked(self._base_peak, total_bytes)
        else:
            self._skip_count = synced
            self._state = "verify_step3"

    def _finish_verify(self, device: torch.device, *, allow_refine: bool) -> None:
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        peak = _peak_memory_bytes(device)
        backoff_limit = int(total_bytes * _BACKOFF_TRIGGER_FRACTION)
        proposed = self._skip_count
        if peak > backoff_limit:
            backed_off = max(0, int(self._skip_count * 0.75))
            if backed_off == self._skip_count and self._skip_count > 0:
                backed_off = self._skip_count - 1
            proposed = backed_off
        elif allow_refine and self._window_did_skip and 0 < self._skip_count < self._total_calls:
            extra_room = self._target_peak - peak
            if extra_room > 0:
                delta = peak - self._base_peak
                if delta > 0:
                    avg_actual = delta / self._skip_count
                    add = int(extra_room / (avg_actual * _PADDING_FACTOR)) if extra_room > 1.5 * avg_actual else 0
                    proposed = min(self._total_calls, self._skip_count + add, self._skip_count * 2)
                else:
                    # Peak stayed flat (e.g. dominated by head GEMM); use calibrated per-layer costs instead of
                    # blindly doubling so refinement cannot jump straight into OOM.
                    remaining = self._calibrated_sizes[: self._total_calls - self._skip_count]
                    add = _choose_suffix_skip_count(remaining, extra_room)
                    proposed = min(self._total_calls, self._skip_count + min(add, max(1, self._skip_count // 2)))
        # Every rank participates unconditionally and observes the same (old, new) pair, keeping states identical.
        old_skip = self._skip_count
        new_skip = self._sync(proposed, device)
        self._skip_count = new_skip
        if allow_refine and new_skip != old_skip and new_skip > 0:
            self._state = "verify_step4"
            return
        self._state = "locked"
        self._log_locked(peak, total_bytes)

    def _log_locked(self, peak_bytes: int, total_bytes: int) -> None:
        if is_global_main_process():
            gib = 1024**3
            logger.info(
                f"Selective gradient checkpointing: skipping checkpoint on {self._skip_count}/{self._total_calls} "
                f"layer calls (peak {peak_bytes / gib:.1f} / {total_bytes / gib:.1f} GiB)"
            )

    @contextlib.contextmanager
    def step(
        self, global_step: int, tokens: int, device: torch.device, *, sync_gradients: bool = True
    ) -> Iterator[None]:
        """Scope one micro-batch ``training_step``. Step 0 stays untouched (optimizer states not yet allocated); step 1
        calibrates across its full gradient-accumulation window; step 2+ uncheckpoints the safe suffix when
        ``0 < tokens <= calibrated`` and only transitions calibration/verify states on ``sync_gradients``."""
        self._did_skip_in_step = False
        if self._state == "disabled" or global_step < 1 or device.type != "cuda":
            yield
            return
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
                self._recompute_bytes.clear()
                torch.cuda.reset_peak_memory_stats(device)
            elif self._window_state in ("verify_step3", "verify_step4"):
                torch.cuda.reset_peak_memory_stats(device)
        else:
            self._microbatch_idx += 1

        self._call_idx = 0
        if self._window_state == "pending":
            self._mode = "calibrate"
            if tokens <= 0:
                self._window_calls_consistent = False
            else:
                self._calibrated_tokens = max(self._calibrated_tokens, tokens)
        elif 0 < tokens <= self._calibrated_tokens and self._skip_count > 0:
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
