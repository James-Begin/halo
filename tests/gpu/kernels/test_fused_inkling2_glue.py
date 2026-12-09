#!/usr/bin/env python
"""Inkling-2-Mini's fused decoder glue matches upstream's ops, forward and backward: the norms that write the next op's
dtype, the output convolutions with the residual adds around them, and the message gate's kernels on inputs unbound
from a ``[..., n, hidden]`` tensor. Each fused op is held to a float64 reference, its error within upstream's own plus
rounding; a strided input must give the bits its contiguous copy gives."""

import math

import torch
from transformers.models.inkling2_loop import modeling_inkling2_loop as loop_modeling

from halo.kernels.fused_inkling2 import fused_dual_rms_norm_cat, fused_rms_norm, fused_short_conv, fused_tanh_mix
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

DEV = "cuda"
UPSTREAM_NORM = loop_modeling.Inkling2LoopRMSNorm.forward
UPSTREAM_CONV = loop_modeling.Inkling2LoopShortConvolution.forward
# Inkling-2-Mini's hidden size, and one that leaves a partial tile in every kernel.
WIDTHS = (2304, 200)
KERNEL_SIZE = 4
EPS = 1e-6


def _floor(*dtypes: torch.dtype | None) -> float:
    """Rounding allowed past upstream's error: a bf16 anywhere in the op bounds the precision of all its results."""
    return 8e-3 if torch.bfloat16 in dtypes else 1e-6


def _randn(shape, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device=DEV).manual_seed(seed), device=DEV).to(dtype)


def _assert_within_upstream(label, fused, upstream, exact, floor) -> None:
    fused_err, upstream_err = max_abs_rel_err(fused, exact), max_abs_rel_err(upstream, exact)
    assert fused_err <= 1.25 * upstream_err + floor, (label, fused_err, upstream_err)


def check_norm(width: int, x_dtype: torch.dtype, weight_dtype: torch.dtype, out_dtype: torch.dtype, seed: int) -> None:
    """``rms_norm(x).to(out_dtype)`` as the decoder layers write it: an fp32 attention residual or the layer's input
    into a weight of the run dtype, cast for the attention or the MLP."""
    norm = loop_modeling.Inkling2LoopRMSNorm(width, EPS).to(DEV)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.3 * _randn((width,), seed))
    norm.to(weight_dtype)
    rows = _randn((3, 77, 1), seed + 1).exp()
    x = (_randn((3, 77, width), seed + 2) * rows).to(x_dtype)
    probe = _randn((3, 77, width), seed + 3).double()

    def run(forward):
        leaf = x.detach().clone().requires_grad_(True)
        norm.weight.grad = None
        out = forward(leaf)
        (out.double() * probe).sum().backward()
        return out.detach(), leaf.grad, norm.weight.grad.clone()

    x64 = x.detach().double().requires_grad_(True)
    w64 = norm.weight.detach().double().requires_grad_(True)
    exact = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + EPS) * w64
    (exact * probe).sum().backward()

    upstream = run(lambda leaf: UPSTREAM_NORM(norm, leaf).to(out_dtype))
    fused = run(lambda leaf: fused_rms_norm(leaf, norm.weight, EPS, out_dtype))
    assert fused[0].dtype == out_dtype and fused[1].dtype == x_dtype and fused[2].dtype == weight_dtype
    floor = _floor(x_dtype, weight_dtype, out_dtype)
    for name, f, u, e in zip(("out", "dx", "dw"), fused, upstream, (exact, x64.grad, w64.grad), strict=True):
        _assert_within_upstream(name, f, u, e, floor)


def check_convolution(
    width: int, x_dtype: torch.dtype, addend_dtype: torch.dtype | None, out_dtype, seed: int
) -> None:
    """The output convolutions as the decoder layers use them: after the attention, its fp32 output plus the block
    residual or, on a block boundary, alone; after the MLP, plus the fp32 residual in the layer's dtype."""
    convolution = loop_modeling.Inkling2LoopShortConvolution(width, KERNEL_SIZE, layer_idx=1, conv_idx=2)
    convolution.to(DEV, torch.float32)
    with torch.no_grad():
        convolution.conv1d.weight.copy_(0.5 * _randn(convolution.conv1d.weight.shape, seed))
    weight = convolution.conv1d.weight
    x = _randn((2, 61, width), seed + 1, x_dtype)
    addend = None if addend_dtype is None else _randn((2, 61, width), seed + 2, addend_dtype)
    probe = _randn((2, 61, width), seed + 3).double()

    def run(forward):
        leaves = [x.detach().clone().requires_grad_(True)]
        if addend is not None:
            leaves.append(addend.detach().clone().requires_grad_(True))
        weight.grad = None
        out = forward(*leaves)
        (out.double() * probe).sum().backward()
        return [out.detach()] + [leaf.grad for leaf in leaves] + [weight.grad.clone()]

    def upstream(x_leaf, addend_leaf=None):
        out = UPSTREAM_CONV(convolution, x_leaf).float()
        return (out if addend_leaf is None else addend_leaf.float() + out).to(out_dtype)

    x64 = x.detach().double().requires_grad_(True)
    w64 = weight.detach().squeeze(1).double().requires_grad_(True)
    exact = x64.clone()
    for lag in range(KERNEL_SIZE):
        exact[:, lag:] = exact[:, lag:] + w64[:, KERNEL_SIZE - 1 - lag] * x64[:, : x64.shape[1] - lag]
    exact = exact / math.sqrt(KERNEL_SIZE + 1)
    add64 = None if addend is None else addend.detach().double().requires_grad_(True)
    exact = exact if add64 is None else exact + add64
    (exact * probe).sum().backward()
    expected = [exact, x64.grad] + ([] if add64 is None else [add64.grad]) + [w64.grad.unsqueeze(1)]

    upstream_results = run(upstream)
    fused_results = run(
        lambda x_leaf, addend_leaf=None: fused_short_conv(
            x_leaf, weight.squeeze(1), KERNEL_SIZE, addend_leaf, out_dtype
        )
    )
    dtypes = [out_dtype, x_dtype] + ([] if addend is None else [addend_dtype]) + [torch.float32]
    assert [t.dtype for t in fused_results] == dtypes, [t.dtype for t in fused_results]
    names = ["out", "dx"] + ([] if addend is None else ["daddend"]) + ["dw"]
    floor = _floor(x_dtype, addend_dtype, out_dtype)
    for name, f, u, e in zip(names, fused_results, upstream_results, expected, strict=True):
        _assert_within_upstream(name, f, u, e, floor)


def _bitwise(label, strided, contiguous) -> None:
    for i, (a, b) in enumerate(zip(strided, contiguous, strict=True)):
        assert a.dtype == b.dtype and torch.equal(a, b), (label, i, (a.float() - b.float()).abs().max().item())


def check_strided_message_gate(width: int, seed: int) -> None:
    """The message gate's inputs as the loop layers hand them over: hidden states and a message unbound from
    ``[..., 3, hidden]`` and ``[..., 4, hidden]``, gate logits split off one projection's output."""
    hidden = _randn((2, 45, 3, width), seed).unbind(-2)[1]
    message = _randn((2, 45, 4, width), seed + 1).unbind(-2)[2]
    gates = _randn((2, 45, 2 * width), seed + 2).chunk(2, dim=-1)
    probe_cat = _randn((2, 45, 2 * width), seed + 3)
    probe_mix = _randn((2, 45, width), seed + 4)

    def run(forward, probe, *inputs):
        leaves = [t.detach().requires_grad_(True) for t in inputs]
        out = forward(*leaves)
        (out.float() * probe).sum().backward()
        return [out.detach()] + [leaf.grad for leaf in leaves]

    def cat(a, b):
        return fused_dual_rms_norm_cat(a, b, EPS, torch.bfloat16)

    assert hidden.stride(-2) == 3 * width and message.stride(-2) == 4 * width
    _bitwise(
        "dual_rms_norm_cat",
        run(cat, probe_cat, hidden, message),
        run(cat, probe_cat, hidden.contiguous(), message.contiguous()),
    )

    mix_inputs = (gates[0], gates[1], hidden, message)
    assert all(not t.is_contiguous() for t in mix_inputs)
    strided_mix = run(fused_tanh_mix, probe_mix, *mix_inputs)
    _bitwise("tanh_mix", strided_mix, run(fused_tanh_mix, probe_mix, *(t.contiguous() for t in mix_inputs)))

    leaves = [t.detach().contiguous().double().requires_grad_(True) for t in mix_inputs]
    fg, mg, h, m = leaves
    exact = (1 - torch.tanh(fg)) * h + torch.tanh(mg) * m
    (exact * probe_mix.double()).sum().backward()
    expected = [exact] + [t.grad for t in leaves]
    for name, fused, reference in zip(("out", "dfg", "dmg", "dh", "dm"), strided_mix, expected, strict=True):
        err = max_abs_rel_err(fused, reference)
        assert err < 1e-5, ("tanh_mix", name, err)


@gpu_test_main(exact_world_size=1, prefix="fused_inkling2_glue", partial_state=False)
def run(ctx) -> dict:
    assert UPSTREAM_NORM.__module__ == UPSTREAM_CONV.__module__ == loop_modeling.__name__, "a patch replaced upstream"
    checks: dict[str, bool] = {}
    bf16, fp32 = torch.bfloat16, torch.float32
    for width in WIDTHS:
        for x_dtype, weight_dtype, out_dtype in ((fp32, bf16, bf16), (bf16, bf16, bf16), (fp32, fp32, fp32)):
            record_check(
                checks,
                f"norm_matches_upstream[{width}-x={x_dtype}-w={weight_dtype}-out={out_dtype}]",
                lambda: check_norm(width, x_dtype, weight_dtype, out_dtype, width),
            )
        cases = (
            ("post_attention", bf16, bf16, fp32),
            ("post_attention_boundary", bf16, None, fp32),
            ("post_mlp", bf16, fp32, bf16),
            ("plain", bf16, None, bf16),
            ("post_mlp_fp32", fp32, fp32, fp32),
        )
        for name, x_dtype, addend_dtype, out_dtype in cases:
            record_check(
                checks,
                f"convolution_matches_upstream[{width}-{name}]",
                lambda: check_convolution(width, x_dtype, addend_dtype, out_dtype, 3 * width),
            )
        record_check(
            checks, f"message_gate_reads_strided_inputs[{width}]", lambda: check_strided_message_gate(width, 7 * width)
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
