#!/usr/bin/env python
"""The fused SFT head's per-step gate unwraps each wrapper once. The unwrap walks every submodule and reads installed
packages' metadata, host work that would otherwise sit before every step's first kernel."""

import types

import pytest
import torch.nn as nn

import halo.trainers.sft as sft
from halo.trainers.sft import DistributedSFTTrainer

_use_fused_sft_head = DistributedSFTTrainer._use_fused_sft_head
_INPUTS = {"labels": object()}


def _fake_self():
    return types.SimpleNamespace(
        LOSS_READS_LOGITS=False,
        parallelism_config=types.SimpleNamespace(tp_size=1, is_pp_mode=False),
        aux_loss_enabled=False,
        label_smoother=None,
        compute_loss_func=None,
        args=types.SimpleNamespace(loss_type="nll"),
        model=types.SimpleNamespace(training=True),
    )


def _fused_forward(*args, **kwargs):
    return None


_fused_forward._halo_fused_sft_head = True


@pytest.fixture
def gate(monkeypatch):
    """The unwraps and installs the gate makes, with one base under every wrapper; ``supported`` sets the install's
    verdict."""
    calls = types.SimpleNamespace(unwraps=[], installs=[], base=nn.Linear(1, 1), supported=True)

    def unwrap(model):
        calls.unwraps.append(model)
        return calls.base

    def install(module):
        calls.installs.append(module)
        if calls.supported:
            module.forward = _fused_forward
        return calls.supported

    monkeypatch.setattr(sft, "fused_sft_head_enabled", lambda: True)
    monkeypatch.setattr(sft, "base_transformers_model", unwrap)
    monkeypatch.setattr(sft, "install_fused_sft_head", install)
    return calls


def test_a_wrapper_is_unwrapped_once_across_steps(gate):
    me, wrapper = _fake_self(), nn.Module()
    assert all(_use_fused_sft_head(me, wrapper, _INPUTS, None) for _ in range(3))
    assert gate.unwraps == [wrapper]
    assert gate.installs == [gate.base]


def test_each_wrapper_is_unwrapped_and_the_base_installed_once(gate):
    me, first, second = _fake_self(), nn.Module(), nn.Module()
    for wrapper in (first, second, first, second):
        assert _use_fused_sft_head(me, wrapper, _INPUTS, None)
    assert gate.unwraps == [first, second]
    assert gate.installs == [gate.base]


def test_a_replaced_forward_is_installed_again_without_a_second_unwrap(gate):
    me, wrapper = _fake_self(), nn.Module()
    assert _use_fused_sft_head(me, wrapper, _INPUTS, None)
    del gate.base.forward  # HF's train()-time Liger pass rebinds forward over an earlier install.
    assert _use_fused_sft_head(me, wrapper, _INPUTS, None)
    assert gate.unwraps == [wrapper]
    assert gate.installs == [gate.base, gate.base]


def test_a_refused_install_is_not_retried(gate):
    gate.supported = False
    me, wrapper = _fake_self(), nn.Module()
    assert not any(_use_fused_sft_head(me, wrapper, _INPUTS, None) for _ in range(3))
    assert gate.unwraps == [wrapper]
    assert gate.installs == [gate.base]


def test_a_collected_wrapper_leaves_the_cache(gate):
    me, wrapper = _fake_self(), nn.Module()
    _use_fused_sft_head(me, wrapper, _INPUTS, None)
    gate.unwraps.clear()
    del wrapper
    assert len(me._fused_sft_head_bases) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
