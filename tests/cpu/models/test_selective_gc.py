"""Unit tests for memory-aware three-tier selective gradient checkpointing: bidirectional tier selection, sub-layer
MLP/attention checkpointing, variable sequence-length guard, gradient-accumulation windows, H100/H200 VRAM safety
margins, OOM disabling, and multi-rank lockstep."""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.models import selective_gc
from halo.models.gradient_checkpointing import run_attn_block_with_selective_gc, run_mlp_with_selective_gc
from halo.models.selective_gc import SelectiveGCController, _choose_layer_tiers, _choose_suffix_skip_count


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    """Selective GC is off unless HALO_SELECTIVE_GC=1; these tests exercise it switched on."""
    monkeypatch.setattr(selective_gc, "_SELECTIVE_GC_ENABLED", True)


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
    # Suffix [1, 1] padded by 1.12 = 2.24 GiB fits in 2.5 GiB; adding 2 GiB (4.48 GiB) does not.
    assert _choose_suffix_skip_count(sizes, int(2.5 * gib)) == 2
    assert _choose_suffix_skip_count(sizes, 0) == 0
    assert _choose_suffix_skip_count(sizes, 10 * gib) == 4


def test_choose_layer_tiers_supports_both_mlp_only_and_attn_only():
    gib = 1024**3
    # 6 layers: full = 3 GiB, mlp = 2 GiB -> attn = 1 GiB each (padded by 1.12).
    full = [3 * gib] * 6
    mlp = [2 * gib] * 6
    # 2-tier fallback when no MLP bytes recorded: 2 * 3 * 1.12 = 6.72 <= 7.0 GiB.
    assert _choose_layer_tiers(full, [0] * 6, int(7.0 * gib)) == (2, 2)
    # mlp_only (keep attn @ 1.12 GiB): all 6 attn = 6.72 GiB fit in 7.0 GiB; 0 full.
    assert _choose_layer_tiers(full, mlp, int(7.0 * gib), sublayer_mode="mlp_only") == (6, 0)
    # 11.5 GiB headroom: all 6 attn (6.72 GiB) + 2 MLP layers (2 * 2.24 = 4.48 -> 11.20 GiB) fit.
    assert _choose_layer_tiers(full, mlp, int(11.5 * gib), sublayer_mode="mlp_only") == (6, 2)
    # attn_only (keep mlp @ 2.24 GiB): 3 MLPs = 6.72 GiB fit in 7.0 GiB; 0 full.
    assert _choose_layer_tiers(full, mlp, int(7.0 * gib), sublayer_mode="attn_only") == (3, 0)
    # 16.0 GiB headroom: all 6 MLPs (13.44 GiB) + 2 Attns (2.24 -> 15.68 GiB) fit.
    assert _choose_layer_tiers(full, mlp, int(16.0 * gib), sublayer_mode="attn_only") == (6, 2)


def test_controller_disabled_and_step0_are_noop():
    ctrl = SelectiveGCController(enabled=False)
    with ctrl.step(1, 4096, torch.device("cpu")):
        assert ctrl.mode == "idle"
        assert ctrl.layer_tier(0) == "full_ckpt"
        assert not ctrl.should_skip_call(0)

    enabled = SelectiveGCController(enabled=True)
    with enabled.step(0, 4096, torch.device("cpu")):
        assert enabled.mode == "idle"


def test_controller_layer_tiers_split_full_ckpt_sublayer_and_full_unckpt():
    ctrl = SelectiveGCController(enabled=True)
    ctrl._mode = "active"
    ctrl._total_calls = 10
    ctrl._middle_skip = 7
    ctrl._full_skip = 3
    ctrl._sublayer_mode = "mlp_only"
    ctrl._calibrated_mlp_sizes = [1024] * 10
    assert [ctrl.layer_tier(i) for i in range(10)] == [
        "full_ckpt",
        "full_ckpt",
        "full_ckpt",
        "mlp_only",
        "mlp_only",
        "mlp_only",
        "mlp_only",
        "full_unckpt",
        "full_unckpt",
        "full_unckpt",
    ]
    assert ctrl.did_skip_in_step

    ctrl._sublayer_mode = "attn_only"
    ctrl._attn_only_capable = set(range(10))
    assert [ctrl.layer_tier(i) for i in range(10)] == [
        "full_ckpt",
        "full_ckpt",
        "full_ckpt",
        "attn_only",
        "attn_only",
        "attn_only",
        "attn_only",
        "full_unckpt",
        "full_unckpt",
        "full_unckpt",
    ]


def test_variable_seq_len_at_constant_tokens_disables_skipping():
    fake = _FakeCudaMemory(total_gib=100.0)
    gib = fake.gib
    ctrl = SelectiveGCController(enabled=True, mem_fraction=0.85)
    cuda_dev = torch.device("cuda", 0)

    with (
        patch.object(torch.cuda, "get_device_properties", fake.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake.get_max_reserved),
    ):
        # Calibrate on 4 x 1024 (4096 tokens, seq_len=1024).
        fake.max_allocated = 50 * gib
        fake.max_reserved = 50 * gib
        with ctrl.step(1, 4096, cuda_dev, sync_gradients=True, seq_len=1024):
            for idx in range(4):
                ctrl.next_call_index()
                ctrl.record_recompute_bytes(idx, 2 * gib)
        assert ctrl.skip_count == 4

        # Next step has the SAME total tokens (4096) but 4x longer seq_len (1 x 4096): must stay idle!
        with ctrl.step(2, 4096, cuda_dev, sync_gradients=True, seq_len=4096):
            assert ctrl.mode == "idle"
            assert ctrl.layer_tier(3) == "full_ckpt"
            assert not ctrl.did_skip_in_step

        # Step with tokens <= 4096 and seq_len <= 1024 activates normally.
        with ctrl.step(3, 2048, cuda_dev, sync_gradients=True, seq_len=1024):
            assert ctrl.mode == "active"
            assert ctrl.layer_tier(3) == "full_unckpt"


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
        with ctrl.step(1, 4096, cuda_dev, sync_gradients=False, seq_len=1024):
            assert ctrl.mode == "calibrate"
            assert ctrl.microbatch_idx == 0
            for idx in range(6):
                assert ctrl.next_call_index() == idx
                ctrl.record_recompute_bytes(idx, 4 * gib)
        assert ctrl.skip_count == 0
        assert sync_calls == []
        assert fake.reset_calls == 1

        # Microbatch 1 (sync_gradients=True) finishes calibration once using reserved peak (15 GiB -> 3 layers @ 4*1.12=4.48 GiB).
        with ctrl.step(1, 4096, cuda_dev, sync_gradients=True, seq_len=1024):
            assert ctrl.mode == "calibrate"
            assert ctrl.microbatch_idx == 1
            for idx in range(6):
                assert ctrl.next_call_index() == idx
                ctrl.record_recompute_bytes(idx, 4 * gib)
        assert fake.reset_calls == 1
        assert ctrl.total_calls == 6
        assert ctrl.skip_count == 3
        assert ctrl.attn_skip_count == 3
        assert sync_calls == [0, 3, 3]

        # Step 2 (verify_step3) across 2 microbatches: peak reserved > 91 GiB triggers backoff only on sync_gradients=True.
        fake.max_allocated = 84 * gib
        fake.max_reserved = 93 * gib
        with ctrl.step(2, 4096, cuda_dev, sync_gradients=False, seq_len=1024):
            assert ctrl.mode == "active"
            assert ctrl.microbatch_idx == 0
            assert ctrl.should_skip_call(5)
        assert ctrl.skip_count == 3  # still mid-window
        assert len(sync_calls) == 3

        with ctrl.step(2, 4096, cuda_dev, sync_gradients=True, seq_len=1024):
            assert ctrl.mode == "active"
            assert ctrl.microbatch_idx == 1
            assert ctrl.should_skip_call(5)
        assert ctrl.skip_count == 2  # backed off from 3 -> int(3*0.75)=2
        assert ctrl.attn_skip_count == 2
        assert sync_calls == [0, 3, 3, 2, 2]


def test_time_per_byte_calibration_selects_attn_only_when_mlp_is_more_compute_dense():
    fake = _FakeCudaMemory(total_gib=100.0)
    gib = fake.gib
    ctrl = SelectiveGCController(enabled=True, mem_fraction=0.85)
    cuda_dev = torch.device("cuda", 0)

    with (
        patch.object(torch.cuda, "get_device_properties", fake.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake.get_max_reserved),
    ):
        # 6 layers: full=3 GiB, mlp=1.25 GiB (15 ms), attn=1.75 GiB (5 ms) -> mlp has 4.2x higher ms/GiB!
        # Headroom = 15 GiB: all 6 MLPs fit (6 * 1.25 * 1.12 = 8.40 GiB) + 3 Attns (3 * 1.75 * 1.12 = 5.88 GiB).
        fake.max_allocated = 70 * gib
        fake.max_reserved = 70 * gib
        with ctrl.step(1, 4096, cuda_dev, sync_gradients=True, seq_len=4096):
            for idx in range(6):
                ctrl.next_call_index()
                ctrl.mark_attn_only_capable(idx)
                ctrl.record_recompute_bytes(idx, int(3.0 * gib))
                ctrl.record_mlp_recompute_bytes(idx, int(1.25 * gib))
                ctrl.record_recompute_time_ms(idx, 20.0)
                ctrl.record_mlp_recompute_time_ms(idx, 15.0)
        assert ctrl.sublayer_mode == "attn_only"
        assert (ctrl.attn_skip_count, ctrl.skip_count) == (6, 3)

        # Backoff over 91 GiB sheds full_skip (3 -> 1) while keeping all 6 MLPs uncheckpointed!
        fake.max_allocated = 92 * gib
        fake.max_reserved = 92 * gib
        with ctrl.step(2, 4096, cuda_dev, sync_gradients=True, seq_len=4096):
            assert ctrl.layer_tier(0) == "attn_only"
            assert ctrl.layer_tier(5) == "full_unckpt"
        assert (ctrl.attn_skip_count, ctrl.skip_count) == (6, 1)


def test_run_mlp_and_attn_sublayer_checkpointing_match_gradients():
    torch.manual_seed(0)

    class _TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Linear(8, 8, bias=False)
            self.w1 = nn.Linear(8, 16, bias=False)
            self.w2 = nn.Linear(16, 8, bias=False)

        def forward(self, x):
            h = run_attn_block_with_selective_gc(self, x, lambda inp: inp + self.attn(inp))
            return h + run_mlp_with_selective_gc(self, h, lambda mod, inp: mod.w2(torch.relu(mod.w1(inp))))

    ref = _TinyLayer()
    test_mlp = _TinyLayer()
    test_attn = _TinyLayer()
    test_mlp.load_state_dict(ref.state_dict())
    test_attn.load_state_dict(ref.state_dict())

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_mlp = x_ref.detach().clone().requires_grad_(True)
    x_attn = x_ref.detach().clone().requires_grad_(True)

    ref(x_ref).sum().backward()

    ctrl = SelectiveGCController(enabled=True)
    mlp_calls, attn_calls = [], []

    def count_mlp(fn, *args):
        mlp_calls.append(fn)
        return checkpoint(fn, *args, use_reentrant=False)

    def count_attn(fn, *args):
        attn_calls.append(fn)
        return checkpoint(fn, *args, use_reentrant=False)

    with ctrl.mlp_checkpoint_scope(count_mlp):
        test_mlp(x_mlp).sum().backward()
    with ctrl.attn_checkpoint_scope(count_attn):
        test_attn(x_attn).sum().backward()

    assert len(mlp_calls) == 1
    assert len(attn_calls) == 1
    assert selective_gc.active_mlp_checkpoint_func() is None
    assert selective_gc.active_attn_checkpoint_func() is None
    torch.testing.assert_close(x_mlp.grad, x_ref.grad)
    torch.testing.assert_close(x_attn.grad, x_ref.grad)
    for (n, p_ref), (_, p_m), (_, p_a) in zip(
        ref.named_parameters(), test_mlp.named_parameters(), test_attn.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p_m.grad, p_ref.grad, msg=f"mlp_only mismatch on {n}")
        torch.testing.assert_close(p_a.grad, p_ref.grad, msg=f"attn_only mismatch on {n}")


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
        assert ctrl.attn_skip_count == 0
        assert ctrl._state == "disabled"

    ctrl2 = SelectiveGCController(enabled=True)
    ctrl2._state = "locked"
    ctrl2._middle_skip = 6
    ctrl2._full_skip = 4
    ctrl2._total_calls = 8
    ctrl2.disable_on_oom()
    assert ctrl2.skip_count == 0
    assert ctrl2.attn_skip_count == 0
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
        r._middle_skip = 3
        r._full_skip = 3
        r._calibrated_tokens = 4096
        r._calibrated_seq_len = 4096
        r._calibrated_sizes = [4 * gib] * 6
        r._calibrated_mlp_sizes = [0] * 6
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
        with r0.step(2, 4096, cuda_dev, sync_gradients=True, seq_len=4096):
            r0.should_skip_call(5)
    with (
        patch.object(torch.cuda, "get_device_properties", fake1.props),
        patch.object(torch.cuda, "reset_peak_memory_stats", fake1.reset_peak),
        patch.object(torch.cuda, "memory_allocated", fake1.get_allocated),
        patch.object(torch.cuda, "max_memory_allocated", fake1.get_max_allocated),
        patch.object(torch.cuda, "max_memory_reserved", fake1.get_max_reserved),
    ):
        with r1.step(2, 8192, cuda_dev, sync_gradients=True, seq_len=8192):
            assert r1.mode == "idle"
    assert len(calls0) == len(calls1) == 2
    assert r0._state == r1._state == "verify_step4"
    assert r0.skip_count == r1.skip_count == 2
    assert r0.attn_skip_count == r1.attn_skip_count == 2
    assert selective_gc.active_selective_gc() is None


def test_run_mlp_with_selective_gc_reentrant_carries_grad_for_trainable_mlp():
    torch.manual_seed(1)

    class _TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return run_mlp_with_selective_gc(self, x, lambda mod, inp: mod.w(inp))

    mlp = _TinyMLP()
    x = torch.randn(2, 4, requires_grad=False)
    ctrl = SelectiveGCController(enabled=True)
    with ctrl.mlp_checkpoint_scope(functools.partial(checkpoint, use_reentrant=True)):
        out = mlp(x)
    out.sum().backward()
    assert mlp.w.weight.grad is not None
    assert mlp.w.weight.grad.abs().sum().item() > 0


def test_choose_layer_tiers_attn_only_accounts_for_non_attn_norms_via_attn_bytes():
    # Each layer saves 5 GiB total: 2.5 GiB inside attention, 1.8 GiB inside MLP, and 0.7 GiB in layernorms/residuals
    # outside both sub-blocks. attn_only keeps norms + MLP = 2.5 GiB (full - attn), not just 1.8 GiB.
    gib = 1024**3
    full = [5 * gib] * 10
    mlp = [int(1.8 * gib)] * 10
    attn = [int(2.5 * gib)] * 10
    headroom = 12 * gib
    middle_no_attn, full_no_attn = selective_gc._choose_layer_tiers(full, mlp, headroom, sublayer_mode="attn_only")
    middle_exact, full_exact = selective_gc._choose_layer_tiers(
        full, mlp, headroom, sublayer_mode="attn_only", attn_bytes=attn
    )
    assert middle_no_attn == 5 and full_no_attn == 0
    assert middle_exact == 4 and full_exact == 0


def test_off_by_default():
    env = {k: v for k, v in os.environ.items() if k != "HALO_SELECTIVE_GC"}
    code = (
        "from halo.models import selective_gc as s; "
        "assert not s.selective_gc_enabled(); "
        "assert s.SelectiveGCController(enabled=True)._state == 'disabled'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
