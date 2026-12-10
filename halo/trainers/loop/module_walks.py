"""The step loop's module walks over flat tuples. transformers calls ``model.train()`` before every training step,
``model.zero_grad()`` after every optimizer step, and hands ``model.parameters()`` to the clip; each recurses through
every submodule through generators. A MoE model holds thousands of modules, so on a host-bound step the three walks
cost several milliseconds that the GPU waits out. The module tree is fixed once training starts, so it is flattened
once; what each walk reads (``training``, ``grad``, ``requires_grad``) is still read on every call."""

from __future__ import annotations

import torch.nn as nn

_WALKS_ATTR = "_halo_module_walks"


class ModuleWalks:
    """``model``'s modules and parameters, flattened once."""

    def __init__(self, model: nn.Module):
        self.modules = tuple(model.modules())
        self.parameters = tuple(model.parameters())

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters if p.requires_grad]


def install_module_walks(model: nn.Module) -> ModuleWalks:
    """Shadow ``model.train`` and ``model.zero_grad`` with flat-tuple versions; idempotent. ``train`` returns at once
    when every module is already in ``mode`` (the upstream call would change nothing: ``PreTrainedModel.train`` acts
    only on a mode change) and otherwise runs the upstream call. ``zero_grad(set_to_none=False)`` keeps the upstream
    call, which also detaches."""
    walks = model.__dict__.get(_WALKS_ATTR)
    if walks is not None:
        return walks
    walks = ModuleWalks(model)
    upstream_train, upstream_zero_grad = model.train, model.zero_grad

    def train(mode: bool = True) -> nn.Module:
        if all(module.training == mode for module in walks.modules):
            return model
        return upstream_train(mode)

    def zero_grad(set_to_none: bool = True) -> None:
        if not set_to_none:
            upstream_zero_grad(set_to_none)
            return
        for param in walks.parameters:
            if param.grad is not None:
                param.grad = None

    # Plain functions land in the instance ``__dict__`` through ``nn.Module.__setattr__`` and shadow the methods.
    model.train = train
    model.zero_grad = zero_grad
    model.__dict__[_WALKS_ATTR] = walks
    return walks


def installed_module_walks(model: nn.Module) -> ModuleWalks | None:
    return model.__dict__.get(_WALKS_ATTR)
