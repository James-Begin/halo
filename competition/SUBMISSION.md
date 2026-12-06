# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-inkling-gpu`

## What changed and why

We sped up Inkling-2-Mini LoRA SFT across the training loop without changing the trained update or micro-batch digests. A custom Triton FlashAttention-2 kernel in `halo/kernels/inkling2_flash_attn.py` replaces per-row FlexAttention on unpadded single-document sequences. It folds softmax sinks into the online normalizer, skips relative-bias loads beyond `rel_extent`, and writes `d_position_bias` without atomics.

Fused Triton kernels in `halo/kernels/fused_inkling2.py` and `halo/kernels/fused_glu.py` cover block and message attention residuals, static and dynamic short convolutions, dual-RMSNorm message gates, sigmoid-gated output projections, softcapped SwiGLU, and native `F.rms_norm`. Memory-aware selective checkpointing in `halo/models/selective_gc.py` measures per-layer-call recompute bytes on step 2 and skips checkpointing on the largest safe suffix of looped layer calls. Frozen-base PEFT LoRA fusion via cuBLAS `addmm_` in `halo/kernels/fused_lora.py`, big-chunk fused linear cross-entropy over supervised tokens in `halo/model_loading/liger/cross_entropy.py`, and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping remove the remaining head, adapter, and optimizer overhead.

## Result

Measured on one NVIDIA H200 on reference row `inkling2-mini-sft-lora-1gpu` against base commit `71fadc48426797d70e9f69a90944587dd86d839a`. Each side ran 25 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. Geometric mean throughput across the 9 points both sides fit rose from 2,437.8 to 5,912.1 tokens/s/GPU, a gain of 2.4252x (+142.52%). Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,119.5 | 2,180.9 | 1.948x | 53.6 | 66.5 |
| seq 1k, batch 16 | 2,705.9 | 7,608.9 | 2.812x | 119.2 | 120.4 |
| seq 2k, batch 1 | 2,214.2 | 4,419.7 | 1.996x | 58.0 | 83.7 |
| seq 2k, batch 8 | 2,871.5 | 7,294.1 | 2.540x | 119.2 | 120.4 |
| seq 4k, batch 1 | 2,687.4 | 7,202.7 | 2.680x | 66.7 | 116.1 |
| seq 4k, batch 5 | 2,905.0 | 7,105.0 | 2.446x | 136.6 | 123.1 |
| seq 8k, batch 1 | 2,746.3 | 6,961.6 | 2.535x | 84.2 | 118.7 |
| seq 8k, batch 2 | 2,816.4 | 6,925.0 | 2.459x | 119.2 | 120.4 |
| seq 16k, batch 1 | 2,614.5 | 6,685.5 | 2.557x | 119.2 | 120.4 |
| seq 32k, batch 1 | OOM | 6,158.3 | fits on head only | - | 108.9 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs one NVIDIA H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about 2 minutes.

## What it builds on

Nothing beyond Halo `71fadc48426797d70e9f69a90944587dd86d839a` and its installed packages: PyTorch, Triton, Liger Kernel, and PEFT.

## Limits

The Triton FlashAttention-2 kernel handles unpadded single-document causal rows in bf16 or fp16 with `head_dim <= 128`. Padded batches, packed multi-document rows, fp32 inputs, and KV-cache decode fall back to FlexAttention or eager attention. Selective checkpointing uses idle VRAM up to 85% of device memory on shorter runs and reverts to full checkpointing if a batch exceeds the calibrated token count or nears the memory cap.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-06
