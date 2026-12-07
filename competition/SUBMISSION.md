# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `sft-step-time`
- Reference row: `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-meta-gpu`

## What changed and why

We sped up Muse-Glimmer-30B LoRA SFT across five training-loop bottlenecks while keeping losses and micro-batch digests matched to base `71fadc48`. Fused Triton and CUDA patches in `halo/kernels/fused_muse_glimmer.py` and `halo/models/families/muse_glimmer.py` cover centered `(1 + w)` RMSNorm, fused centered RMSNorm with residual addition, sigmoid-gated attention output multiplication, native `F.rms_norm`, fused GLU MLP, fused Liger RoPE, contiguous QK norm before transpose, and folding `qk_scale_factor` into attention scaling.

Memory-aware selective checkpointing in `halo/models/selective_gc.py` calibrates per-layer recompute bytes on step 2 under non-reentrant checkpointing via a `try/finally` hook and skips checkpointing on the largest safe suffix of decoder layers. Frozen-base PEFT LoRA fusion via cuBLAS `addmm_` in `halo/kernels/fused_lora.py`, big-chunk fused linear cross-entropy over supervised tokens in `halo/model_loading/liger/cross_entropy.py`, and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping remove the remaining adapter, head, and optimizer overhead.

## Result

Measured on one NVIDIA H200 on reference row `muse-glimmer-30b-sft-lora-1gpu` against base commit `71fadc48426797d70e9f69a90944587dd86d839a`. Each side ran 25 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. Geometric mean throughput across the 9 points both sides fit rose from 2,307.1 to 3,628.0 tokens/s/GPU, a gain of 1.5726x (+57.26%). Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,603.1 | 3,472.2 | 2.166x | 61.1 | 75.3 |
| seq 1k, batch 16 | 2,515.9 | 3,537.8 | 1.406x | 111.8 | 116.1 |
| seq 2k, batch 1 | 2,139.8 | 4,189.6 | 1.958x | 64.4 | 93.0 |
| seq 2k, batch 8 | 2,498.1 | 3,510.0 | 1.405x | 111.8 | 116.1 |
| seq 4k, batch 1 | 2,354.2 | 4,204.7 | 1.786x | 71.2 | 117.5 |
| seq 4k, batch 5 | 2,482.7 | 3,442.0 | 1.386x | 125.3 | 117.7 |
| seq 8k, batch 1 | 2,436.9 | 3,638.4 | 1.493x | 84.7 | 117.9 |
| seq 8k, batch 2 | 2,476.4 | 3,424.4 | 1.383x | 111.8 | 116.1 |
| seq 16k, batch 1 | 2,434.9 | 3,342.9 | 1.373x | 111.8 | 116.1 |
| seq 32k, batch 1 | OOM | 3,133.6 | fits on head only | - | 122.6 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs one NVIDIA H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about 2 minutes.

## What it builds on

Nothing beyond Halo `71fadc48426797d70e9f69a90944587dd86d839a` and its installed packages: PyTorch, Triton, Liger Kernel, and PEFT.

## Limits

The Muse Glimmer patches run on CUDA and fall back to upstream Python modules on CPU. Selective checkpointing uses idle VRAM up to 85% of device memory on shorter runs and reverts to full checkpointing whenever a batch exceeds the calibrated token count or nears the memory cap.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-06
