# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `sft-step-time`
- Reference row: `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-meta-gpu`

## What changed and why

We sped up Muse-Glimmer-30B LoRA SFT across the CUDA forward/backward path and memory schedule while keeping losses and micro-batch digests matched to base `71fadc48`.

### Primary contribution unique to `opt-meta`

- `halo/kernels/fused_muse_glimmer.py` and `halo/models/families/muse_glimmer.py`: fused Triton and CUDA forward patches covering centered `1 + w` RMSNorm, fused centered RMSNorm with residual addition, sigmoid-gated attention output multiplication, native `F.rms_norm`, fused GLU MLP, fused Liger RoPE, contiguous QK norm before transpose, and folding `qk_scale_factor` into attention scaling.
- `halo/kernels/fused_glu.py` and `halo/kernels/fused_lora.py`: coalesced 4-lane `Philox4x-7r` fused frozen-base PEFT LoRA and 1-pass recompute-GLU `down_proj` backward at `BLOCK=1024`, `num_warps=8`, reaching 2,929 GB/s on H200. Recomputing the GLU output and LoRA dropout mask in one pass cuts saved MLP activation memory from 3.455 to 1.726 GiB per layer on Muse-Glimmer-30B while keeping small launch-bound batches on ATen dropout below 16M and 32M elements.
- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: exact-`attn_bytes` bidirectional 3-tier sub-layer selective checkpointing across `full-skip`, `attn-only`, `mlp-only`, and full checkpointing, calibrated on step 2 with variable `seq_len` and `gradient_accumulation_steps` guards.

### Shared Halo training-loop code

The following shared files are also present in our other tracks and are credited on `opt-hf`:

- `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/grad_clipping.py`: big-chunk fused linear cross-entropy over supervised tokens and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.

## Result

Measured on one NVIDIA H200 with 141 GiB memory on Modal Sandboxes against base commit `71fadc48426797d70e9f69a90944587dd86d839a` from clean head commit `a794ca2a5890`. Each side ran 25 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. Geometric mean throughput across the 9 points both sides fit rose from 2,346.5 to 3,873.7 tokens/s/GPU, a gain of 1.6508x or +65.08%. Peak allocated memory stayed between 115.6 and 117.4 GiB across all large points compared to 125.3 GiB on base `seq 4k, batch 5`, and `seq 32k, batch 1` fits on head at 3,242.1 tokens/s/GPU using 115.6 GiB where base OOMs. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, and matched `728/728` optimizer parameter updates.

The submitted tip differs from that commit in one training-path change: selective checkpointing in `halo/trainers/distributed_trainer.py` now turns on for single-rank jobs only, where it used to turn on whenever PP, EP and CP were off. Both conditions hold on this one-GPU row, so the submitted tip runs the code path measured here.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,547.6 | 3,213.5 | 2.077x | 61.1 | 74.3 |
| seq 1k, batch 16 | 2,606.5 | 3,894.4 | 1.494x | 111.8 | 116.2 |
| seq 2k, batch 1 | 2,164.1 | 4,281.2 | 1.978x | 64.4 | 87.0 |
| seq 2k, batch 8 | 2,581.1 | 3,840.3 | 1.488x | 111.8 | 116.2 |
| seq 4k, batch 1 | 2,406.3 | 4,584.2 | 1.905x | 71.2 | 100.3 |
| seq 4k, batch 5 | 2,559.7 | 3,659.7 | 1.430x | 125.3 | 116.8 |
| seq 8k, batch 1 | 2,485.9 | 4,258.3 | 1.713x | 84.7 | 117.4 |
| seq 8k, batch 2 | 2,522.8 | 3,697.0 | 1.465x | 111.8 | 116.2 |
| seq 16k, batch 1 | 2,478.3 | 3,614.0 | 1.458x | 111.8 | 117.0 |
| seq 32k, batch 1 | OOM | 3,242.1 | fits on head only | - | 115.6 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs one NVIDIA H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about 2 minutes.

## Platforms used

- Modal Sandboxes and Volume v2: ran H200 Triton microbenchmarks for coalesced `Philox4x-7r` dropout and fused GLU-down backward, exact-mask fp32 parity tests with max error at or below 2.24e-07, v4 and v5 memory calibration previews, and the official clean-HEAD 3-repeat `compare.py run muse-glimmer-30b-sft-lora-1gpu` benchmark, taking about 3.7 GPU-hours and about $17 of Modal credits.
- HuggingFace Jobs: ran earlier H200 development sweeps and `cpu-upgrade` `ruff` and `pytest -m cpu` verification runs with 820 passed and 4,195 subtests passed on `a794ca2a`.

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Accelerate `1.11.0`, and TRL `1.14.2`. No new dependencies were added.

## Limits

The Muse Glimmer patches run on CUDA and fall back to upstream Python modules on CPU. Coalesced `Philox4x-7r` recomputation activates on CUDA above launch-bound element thresholds of 16M for linear LoRA and 32M for GLU-down and falls back to ATen dropout below them. Sub-layer selective checkpointing uses idle VRAM up to 85% of device memory with an 88% hard cap and a 10% free-memory floor, gates skipping on both `seq_len` and `tokens`, updates calibration only on `accelerator.sync_gradients` steps, and reverts to full checkpointing near the memory cap.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
