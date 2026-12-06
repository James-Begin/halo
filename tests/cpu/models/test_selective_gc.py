"""Unit tests for memory-aware selective gradient checkpointing suffix selection and state transitions."""

from __future__ import annotations

import pytest
import torch

from halo.models.selective_gc import SelectiveGCController, _choose_suffix_skip_count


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
