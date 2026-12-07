# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `sft-step-time`
- Reference row: `qwen3-4b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-hf-gpu`

## What changed and why

We sped up Qwen3-4B LoRA SFT across the training loop while keeping losses, gradient norms, and micro-batch digests matched to base `71fadc48`. Dense Qwen3 CUDA patches in `halo/models/families/qwen3.py` install in-place `LigerRMSNormFunction`, fused GLU MLP, and fused Liger RoPE when Liger is disabled.

Memory-aware selective checkpointing in `halo/models/selective_gc.py` calibrates per-layer recompute bytes on step 2 under non-reentrant checkpointing via a `try/finally` hook and skips checkpointing on the largest safe suffix of decoder layers. Frozen-base PEFT LoRA fusion via cuBLAS `addmm_` in `halo/kernels/fused_lora.py`, big-chunk fused linear cross-entropy over supervised tokens in `halo/model_loading/liger/cross_entropy.py`, and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping remove the remaining adapter, head, and optimizer overhead.

## Result

Measured on one NVIDIA H200 on reference row `qwen3-4b-sft-lora-1gpu` against base commit `71fadc48426797d70e9f69a90944587dd86d839a`. Each side ran 100 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. Geometric mean throughput across all 12 reference points rose from 9,523.6 to 13,029.8 tokens/s/GPU, a gain of 1.3682x (+36.82%). Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 2,706.2 | 5,128.1 | 1.895x | 9.3 | 14.4 |
| seq 1k, batch 32 | 15,822.1 | 20,904.9 | 1.321x | 42.1 | 116.3 |
| seq 2k, batch 1 | 5,391.2 | 10,166.4 | 1.886x | 10.4 | 20.5 |
| seq 2k, batch 32 | 15,554.3 | 18,439.3 | 1.185x | 75.8 | 117.8 |
| seq 4k, batch 1 | 10,591.5 | 17,996.0 | 1.699x | 12.5 | 32.5 |
| seq 4k, batch 16 | 14,563.4 | 17,157.2 | 1.178x | 75.8 | 117.8 |
| seq 8k, batch 1 | 12,025.7 | 17,808.4 | 1.481x | 16.7 | 54.6 |
| seq 8k, batch 8 | 12,946.4 | 15,053.7 | 1.163x | 75.8 | 117.8 |
| seq 16k, batch 1 | 10,328.3 | 14,770.0 | 1.430x | 25.2 | 99.0 |
| seq 16k, batch 4 | 10,553.0 | 12,068.5 | 1.144x | 75.8 | 117.8 |
| seq 32k, batch 1 | 7,658.6 | 9,323.7 | 1.217x | 42.1 | 116.4 |
| seq 32k, batch 2 | 7,734.5 | 8,661.9 | 1.120x | 75.8 | 117.8 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Needs one NVIDIA H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about 2 minutes.

## What it builds on

Nothing beyond Halo `71fadc48426797d70e9f69a90944587dd86d839a` and its installed packages: PyTorch, Triton, Liger Kernel, and PEFT.

## Limits

The dense Qwen3 patches run on CUDA and fall back to upstream modules on CPU or when Liger already replaces them. Selective checkpointing uses idle VRAM up to 85% of device memory on runs with headroom and reverts to full checkpointing whenever a batch exceeds the calibrated token count or nears the memory cap.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-07
