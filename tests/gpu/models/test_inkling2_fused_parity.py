#!/usr/bin/env python
"""Every fused Inkling 2 kernel against upstream's math at once. The tiny Inkling 2 and Inkling-2-Mini in fp32, with
the toolkit's patches, run their Triton kernels on CUDA and hand off to upstream's ops on CPU, so the two devices must
agree in logits and in every gradient: fully trained, which reaches each kernel's weight gradients, and as the
benchmark trains them, frozen under fused LoRA on the attention projections. The rows run past the sliding window, the
relative extent and, at a lowered floor, into the log scale."""

import copy

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels.fused_lora import fused_peft_lora_forward
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

LENGTH = 48
# Under LENGTH, so the full-attention layers' queries and relative states take the log scale's factor past it.
LOG_SCALING_N_FLOOR = 20
TOLERANCE = 2e-4


def _forward_backward(model, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
    model.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    position_ids = torch.arange(input_ids.shape[1], device=device).expand_as(input_ids)
    logits = model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
    logits.float().square().mean(-1).sum().backward()
    grads = {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach().cpu(), grads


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
    cuda_logits, cuda_grads = _forward_backward(copy.deepcopy(model).to("cuda"), input_ids)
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
    return {"checks": checks}


if __name__ == "__main__":
    run()
