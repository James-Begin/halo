#!/usr/bin/env python
"""Every fused Inkling 2 kernel against upstream's math at once. The tiny Inkling 2 and Inkling-2-Mini in fp32, with
the toolkit's patches, run their Triton kernels on CUDA and hand off to upstream's ops on CPU, so the two devices must
agree in logits and in every gradient: fully trained, which reaches each kernel's weight gradients, and as the
benchmark trains them, frozen under fused LoRA on the attention projections. The rows run past the sliding window, the
relative extent and, at a lowered floor, into the log scale. In bf16, where Inkling-2-Mini's fused decoder layers round
where upstream's casts do, their error against an fp32 run must stay within the upstream layers' own."""

import contextlib
import copy

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels.fused_lora import fused_peft_lora_forward
from halo.models.families import inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import fp32_pinned_names
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

LENGTH = 48
# Under LENGTH, so the full-attention layers' queries and relative states take the log scale's factor past it.
LOG_SCALING_N_FLOOR = 20
TOLERANCE = 2e-4
# Past the upstream layers' own bf16 error: a rounding flip moves an element by one bf16 step, 2**-8 of its magnitude.
BF16_FLOOR = 8e-3


def _forward_backward(model, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
    model.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    position_ids = torch.arange(input_ids.shape[1], device=device).expand_as(input_ids)
    logits = model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
    logits.float().square().mean(-1).sum().backward()
    grads = {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach().cpu(), grads


@contextlib.contextmanager
def _recording_fused_decisions():
    """Whether each Inkling-2-Mini decoder-layer call made inside took the fused path."""
    decide = inkling2._fuses_decoder_layer
    decisions = []

    def recorded(*args):
        decisions.append(decide(*args))
        return decisions[-1]

    inkling2._fuses_decoder_layer = recorded
    try:
        yield decisions
    finally:
        inkling2._fuses_decoder_layer = decide


def check_cuda_matches_cpu(family: str, lora: bool) -> None:
    apply_inkling2_patches()
    patch_layer_forward(PeftLoraLinear, fused_peft_lora_forward)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"log_scaling_n_floor": LOG_SCALING_N_FLOOR})
    excite_messages(model)
    model.config._attn_implementation = "eager"
    if lora:
        targets = list(TINY_MOE_FAMILIES[family].attention_targets)
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets))
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_(std=0.02)
    input_ids = torch.randint(3, model.config.vocab_size, (2, LENGTH), generator=torch.Generator().manual_seed(1))
    cpu_logits, cpu_grads = _forward_backward(model, input_ids)
    with _recording_fused_decisions() as decisions:
        cuda_logits, cuda_grads = _forward_backward(copy.deepcopy(model).to("cuda"), input_ids)
    if family == "inkling2_loop_text":
        assert decisions and all(decisions), f"decoder layers fell back to upstream: {decisions}"
    assert cpu_grads.keys() == cuda_grads.keys(), sorted(cpu_grads.keys() ^ cuda_grads.keys())
    assert len(cpu_grads) > 0
    logits_gap = ((cuda_logits - cpu_logits).abs().max() / cpu_logits.abs().max()).item()
    gaps = {
        name: ((cuda_grads[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-6)).item()
        for name, grad in cpu_grads.items()
    }
    worst = max(gaps, key=gaps.get)
    log(
        f"  {family} lora={lora}: logits gap {logits_gap:.2e}, worst of {len(gaps)} gradients {gaps[worst]:.2e} ({worst})"
    )
    assert logits_gap < TOLERANCE, f"logits differ by {logits_gap:.2e}"
    assert gaps[worst] < TOLERANCE, f"{worst} gradient differs by {gaps[worst]:.2e}"


def check_fused_decoder_within_upstream_bf16() -> None:
    """Inkling-2-Mini in bf16 with its fp32 pins, as the loader keeps them, against the same weights in fp32 on CPU:
    logits and gradients of the fused decoder layers err no more than the upstream layers do, plus rounding."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["inkling2_loop_text"], overrides={"log_scaling_n_floor": LOG_SCALING_N_FLOOR}
    )
    excite_messages(model)
    model.config._attn_implementation = "eager"
    pinned = fp32_pinned_names(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in pinned:
                param.copy_(param.bfloat16())
    run_model = copy.deepcopy(model).to("cuda")
    for name, param in run_model.named_parameters():
        if name not in pinned:
            param.data = param.data.bfloat16()
    input_ids = torch.randint(3, model.config.vocab_size, (2, LENGTH), generator=torch.Generator().manual_seed(1))
    exact_logits, exact_grads = _forward_backward(model, input_ids)
    with _recording_fused_decisions() as decisions:
        fused_logits, fused_grads = _forward_backward(run_model, input_ids)
    assert decisions and all(decisions), f"decoder layers fell back to upstream: {decisions}"
    fuses = inkling2._fuses_decoder_layer
    inkling2._fuses_decoder_layer = lambda *args: False
    try:
        upstream_logits, upstream_grads = _forward_backward(run_model, input_ids)
    finally:
        inkling2._fuses_decoder_layer = fuses
    assert fused_grads.keys() == upstream_grads.keys() == exact_grads.keys()
    pairs = [("logits", fused_logits, upstream_logits, exact_logits)]
    pairs += [(name, fused_grads[name], upstream_grads[name], exact) for name, exact in exact_grads.items()]
    for name, fused, upstream, exact in pairs:
        fused_err, upstream_err = max_abs_rel_err(fused, exact), max_abs_rel_err(upstream, exact)
        assert fused_err <= 1.25 * upstream_err + BF16_FLOOR, (name, fused_err, upstream_err)
    log(
        f"  bf16 logits error: fused {max_abs_rel_err(fused_logits, exact_logits):.2e}, upstream "
        f"{max_abs_rel_err(upstream_logits, exact_logits):.2e} over {len(pairs) - 1} gradients"
    )


@gpu_test_main(exact_world_size=1, prefix="inkling2_fused_parity", partial_state=False)
def run(ctx) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks: dict[str, bool] = {}
    for family in ("inkling2_text", "inkling2_loop_text"):
        for lora in (False, True):
            record_check(
                checks, f"cuda_matches_cpu[{family}-lora={lora}]", lambda: check_cuda_matches_cpu(family, lora)
            )
    record_check(checks, "fused_decoder_within_upstream_bf16", check_fused_decoder_within_upstream_bf16)
    return {"checks": checks}


if __name__ == "__main__":
    run()
