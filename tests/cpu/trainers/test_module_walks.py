#!/usr/bin/env python
"""The step loop's flat module walks keep the upstream calls' effects: ``train`` skips the recursive call only when
every module is already in the mode and restores a module left in eval otherwise, ``zero_grad`` clears every
parameter's gradient, frozen ones included, and the clip takes the parameters trainable at the call."""

import types

import pytest
import torch
import torch.nn as nn

from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.module_walks import install_module_walks, installed_module_walks


class _CountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5), nn.Linear(4, 2))
        self.frozen = nn.Linear(2, 2)
        self.frozen.weight.requires_grad_(False)
        self.upstream_train_calls = 0

    def train(self, mode: bool = True):
        self.upstream_train_calls += 1
        return super().train(mode)


def _backward(model: nn.Module) -> None:
    model.frozen.weight.grad = torch.ones_like(model.frozen.weight)
    model.frozen(model.body(torch.randn(3, 4))).sum().backward()


def test_train_skips_the_walk_only_when_every_module_is_in_mode():
    model = _CountingModel()
    install_module_walks(model)
    assert model.train() is model and model.upstream_train_calls == 0
    model.body[1].eval()
    model.train()
    assert model.upstream_train_calls == 1 and all(m.training for m in model.modules())
    model.eval()
    assert model.upstream_train_calls == 2 and not any(m.training for m in model.modules())


def test_zero_grad_clears_every_gradient_and_keeps_the_in_place_zero():
    model = _CountingModel()
    install_module_walks(model)
    _backward(model)
    model.zero_grad(set_to_none=False)
    assert all(p.grad is not None and not p.grad.any() for p in model.parameters())
    _backward(model)
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_install_is_idempotent_and_the_clip_reads_requires_grad_per_call():
    model = _CountingModel()
    walks = install_module_walks(model)
    assert install_module_walks(model) is walks and installed_module_walks(model) is walks
    seen = []
    host = types.SimpleNamespace(
        accelerator=types.SimpleNamespace(clip_grad_norm_=lambda params, max_norm: seen.append(params)),
        args=types.SimpleNamespace(max_grad_norm=1.0),
        _has_mixed_mesh_grads=lambda _model: False,
    )
    DistributedTrainerMixin._clip_grad_norm(host, model)
    model.body[0].weight.requires_grad_(False)
    DistributedTrainerMixin._clip_grad_norm(host, model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(seen[0]) == len(trainable) + 1
    assert [id(p) for p in seen[1]] == [id(p) for p in trainable]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
