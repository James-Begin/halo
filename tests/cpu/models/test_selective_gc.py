"""Unit tests for memory-aware selective gradient checkpointing suffix selection, gradient-accumulation windows,
reserved-VRAM safety limits, OOM disabling, and multi-rank collective lockstep."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.models import selective_gc
from halo.models.selective_gc import SelectiveGCController, _choose_suffix_skip_count


class _FakeCudaMemory:
    def __init__(self, total_gib: float = 100.0):
        self.gib = 1024**3
        self.total = int(total_gib * self.gib)
        self.allocated = 0
        self.max_allocated = 0
        self.max_reserved = 0
        self.reset_calls = 0

    def props(self, _device):
        return SimpleNamespace(total_memory=self.total)

    def reset_peak(self, _device):
        self.reset_calls += 1

    def get_allocated(self, _device):
        return self.allocated

    def get_max_allocated(self, _device):
        return self.max_allocated

    def get_max_reserved(self, _device):
        return self.max_reserved


def test_suffix_skip_count_respects_padding_and_order():
    gib = 1024**3
    sizes = [2 * gib, 2 * gib, 1 * gib, 1 * gib]
    # Suffix [1, 1] padded by 1.08 = 2.16 GiB fits in 2.5 GiB; adding 2 GiB (4.32 GiB) does not.
    assert _choose_suffix_skip_count(sizes, int(2.5 * gib)) == 2
    assert _choose_suffix_skip_count(sizes, 0) == 0
    assert _choose_suffix_skip_count(sizes, 10 * gib) == 4


def test_controller_disabled_and_step0_are_noop():
    ctrl = SelectiveGCController(enabled=False)
    with ctrl.step(1, 4096, torch.device("cpu")):
        assert ctrl.mode == "idle"
        assert not ctrl.should_skip_call(0)

    enabled = SelectiveGCController(enabled=True)
    with enabled.step(0, 4096, torch.device("cpu")):
        assert enabled.mode == "idle"


def test_controller_should_skip_targets_suffix():
    ctrl = SelectiveGCController(enabled=True)
    ctrl._mode = "active"
    ctrl._total_calls = 10
    ctrl._skip_count = 4
    skipped = [i for i in range(10) if ctrl.should_skip_call(i)]
    assert skipped == [6, 7, 8, 9]
    assert ctrl.did_skip_in_step


def test_grad_accum_window_waits_for_sync_gradients_and_checks_reserved_peak():
    fake = _FakeCudaMemory(total_gib=100.0)
    gib = fake.gib
    sync_calls: list[int] = []
    ctrl = SelectiveGCController(enabled=True, mem_fraction=0.85, sync_min=lambda v, _d: (sync_calls.append(v), v)[1])
    cuda_dev = torch.device("cuda", 0)

    with (
        patch.object(torch.cuda, "get_device_properties", fake.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake.get_max_reserved),
    ):
        # Step 1 with gradient_accumulation_steps=2: microbatch 0 must NOT finish calibration early.
        fake.max_allocated = 50 * gib
        fake.max_reserved = 70 * gib  # leaves 15 GiB headroom to 85 GiB target (NOT 35 GiB!)
        with ctrl.step(1, 4096, cuda_dev, sync_gradients=False):
            assert ctrl.mode == "calibrate"
            assert ctrl.microbatch_idx == 0
            for idx in range(6):
                assert ctrl.next_call_index() == idx
                ctrl.record_recompute_bytes(idx, 4 * gib)
        assert ctrl.skip_count == 0
        assert sync_calls == []
        assert fake.reset_calls == 1

        # Microbatch 1 (sync_gradients=True) finishes calibration once using reserved peak (15 GiB -> 3 layers @ 4*1.08=4.32 GiB).
        with ctrl.step(1, 4096, cuda_dev, sync_gradients=True):
            assert ctrl.mode == "calibrate"
            assert ctrl.microbatch_idx == 1
            for idx in range(6):
                assert ctrl.next_call_index() == idx
                ctrl.record_recompute_bytes(idx, 4 * gib)
        assert fake.reset_calls == 1
        assert ctrl.total_calls == 6
        assert ctrl.skip_count == 3
        assert sync_calls == [3]

        # Step 2 (verify_step3) across 2 microbatches: peak reserved > 91 GiB triggers backoff only on sync_gradients=True.
        fake.max_allocated = 84 * gib
        fake.max_reserved = 93 * gib
        with ctrl.step(2, 4096, cuda_dev, sync_gradients=False):
            assert ctrl.mode == "active"
            assert ctrl.microbatch_idx == 0
            assert ctrl.should_skip_call(5)
        assert ctrl.skip_count == 3  # still mid-window
        assert len(sync_calls) == 1

        with ctrl.step(2, 4096, cuda_dev, sync_gradients=True):
            assert ctrl.mode == "active"
            assert ctrl.microbatch_idx == 1
            assert ctrl.should_skip_call(5)
        assert ctrl.skip_count == 2  # backed off from 3 -> int(3*0.75)=2
        assert sync_calls == [3, 2]


def test_disable_on_oom_and_zero_token_disables():
    fake = _FakeCudaMemory(total_gib=100.0)
    ctrl = SelectiveGCController(enabled=True)
    cuda_dev = torch.device("cuda", 0)
    with (
        patch.object(torch.cuda, "get_device_properties", fake.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake.get_max_reserved),
    ):
        with ctrl.step(1, 0, cuda_dev, sync_gradients=True):
            ctrl.next_call_index()
            ctrl.record_recompute_bytes(0, 1024**3)
        assert ctrl.skip_count == 0
        assert ctrl._state == "disabled"

    ctrl2 = SelectiveGCController(enabled=True)
    ctrl2._state = "locked"
    ctrl2._skip_count = 4
    ctrl2._total_calls = 8
    ctrl2.disable_on_oom()
    assert ctrl2.skip_count == 0
    assert ctrl2._state == "disabled"


def test_multirank_verify_runs_sync_unconditionally():
    fake0, fake1 = _FakeCudaMemory(100.0), _FakeCudaMemory(100.0)
    gib = fake0.gib
    calls0, calls1 = [], []
    r0 = SelectiveGCController(enabled=True, sync_min=lambda v, _d: (calls0.append(v), min(v, 2))[1])
    r1 = SelectiveGCController(enabled=True, sync_min=lambda v, _d: (calls1.append(v), min(v, 2))[1])
    for r in (r0, r1):
        r._state = "verify_step3"
        r._total_calls = 6
        r._skip_count = 3
        r._calibrated_tokens = 4096
        r._calibrated_sizes = [4 * gib] * 6
        r._base_peak = 50 * gib
        r._target_peak = 85 * gib
    cuda_dev = torch.device("cuda", 0)
    fake0.max_reserved = 95 * gib  # rank 0 triggers backoff
    fake1.max_reserved = 60 * gib  # rank 1 has tokens > calibrated (idle!)
    with (
        patch.object(torch.cuda, "get_device_properties", fake0.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake0.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake0.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake0.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake0.get_max_reserved),
    ):
        with r0.step(2, 4096, cuda_dev, sync_gradients=True):
            r0.should_skip_call(5)
    with (
        patch.object(torch.cuda, "get_device_properties", fake1.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake1.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake1.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake1.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake1.get_max_reserved),
    ):
        with r1.step(2, 8192, cuda_dev, sync_gradients=True):
            assert r1.mode == "idle"
    assert len(calls0) == len(calls1) == 1
    assert r0._state == r1._state == "verify_step4"
    assert r0.skip_count == r1.skip_count == 2
    assert selective_gc.active_selective_gc() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
