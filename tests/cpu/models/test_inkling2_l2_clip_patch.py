"""Inkling 2's fused L2-clip patches: installed on both modeling modules, upstream's own forwards off CUDA, and the
log-scaled clip's factor upstream's, kept once per forward."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models.families.inkling2 import _log_scale_factor, apply_inkling2_patches


def _pristine(modeling):
    """A second execution of the modeling module: the patches replace the imported classes' forwards process-wide."""
    spec = importlib.util.find_spec(modeling.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


CLIP_CLASSES = ("L2Clip", "ScaledL2Clip", "LogScaledL2Clip")
PRISTINE = {
    prefix: _pristine(m) for m, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop"))
}
CONFIG = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=8)


@pytest.mark.parametrize(
    "modeling, prefix", [(inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")]
)
def test_apply_installs_the_fused_clips(modeling, prefix):
    apply_inkling2_patches()
    for name in CLIP_CLASSES:
        assert getattr(modeling, f"{prefix}{name}").forward is not getattr(PRISTINE[prefix], f"{prefix}{name}").forward


@pytest.mark.parametrize(
    "modeling, prefix", [(inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_off_cuda_the_clips_are_upstreams(modeling, prefix, dtype):
    apply_inkling2_patches()
    generator = torch.Generator().manual_seed(0)
    x = (torch.randn(2, 11, 3, 16, generator=generator) * torch.rand(2, 11, 3, 1, generator=generator) * 9).to(dtype)
    positions = torch.arange(11).expand(2, 11) + torch.tensor([[0], [20]])
    builds = {
        "L2Clip": lambda cls: cls(8.0),
        "ScaledL2Clip": lambda cls: cls(3, 16, 8.0),
        "LogScaledL2Clip": lambda cls: cls(CONFIG, 3, 16, 8.0),
    }
    for name in CLIP_CLASSES:
        patched = builds[name](getattr(modeling, f"{prefix}{name}")).to(dtype)
        pristine = builds[name](getattr(PRISTINE[prefix], f"{prefix}{name}")).to(dtype)
        if hasattr(patched, "scale"):
            with torch.no_grad():
                patched.scale.copy_(torch.rand(3, 16, generator=generator) + 0.5)
                pristine.scale.copy_(patched.scale)
        args = (x,) if name == "L2Clip" else (x, positions)
        assert torch.equal(patched(*args), pristine(*args)), name


def test_the_log_scale_factor_is_upstreams_and_kept_per_forward():
    """The fused log-scaled clip's factor is upstream ``LogScale``'s, computed once per forward's ``position_ids`` and
    constants."""
    positions = torch.arange(11).expand(2, 11) + torch.tensor([[0], [20]])
    x = torch.ones(2, 11, 3, 16)
    factor = _log_scale_factor(inkling2_loop_modeling.Inkling2LoopLogScale(CONFIG), positions)
    assert torch.equal(
        x * factor[..., None, None], PRISTINE["Inkling2Loop"].Inkling2LoopLogScale(CONFIG)(x, positions)
    )
    assert factor.max() > 1.0
    assert _log_scale_factor(inkling2_loop_modeling.Inkling2LoopLogScale(CONFIG), positions) is factor
    other = SimpleNamespace(log_scaling_alpha=0.2, log_scaling_n_floor=8)
    assert not torch.equal(_log_scale_factor(other, positions), factor)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
