# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-inkling-gpu`

## What changed and why

We sped up Inkling-2-Mini LoRA SFT across the training loop without changing the trained update, step-1 gradient norms, or micro-batch digests.

### Primary contribution unique to `opt-inkling`

Roughly 1,960 lines of Inkling-2-specific code drive the track speedup:

- `halo/kernels/inkling2_flash_attn.py`: custom Triton FlashAttention-2 kernel for unpadded single-document sequences with matching query and key lengths. It processes all batch rows in one launch, folds softmax sinks directly into the online normalizer, skips relative-bias loads outside `rel_extent`, and writes `d_position_bias` without atomics.
- `halo/kernels/fused_inkling2.py` and `halo/kernels/fused_glu.py`: fused Triton kernels for Inkling-2 block and message attention residuals, static and dynamic short convolutions with eager fallback above `head_dim` 256, dual-RMSNorm message gates, sigmoid-gated output projections, softcapped SwiGLU, and native `F.rms_norm`.
- `halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`, and `halo/distributed/expert_parallel/families/inkling2.py`: wires the Inkling-2 kernels into the model and detects packed multi-document rows from non-consecutive `position_ids`.

### Shared Halo training-loop code

The following shared files are also present in our other tracks and are credited on `opt-hf`:

- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: memory-aware selective gradient checkpointing with per-call recompute byte calibration, variable sequence-length and `gradient_accumulation_steps` guards, and an 85% VRAM target with a 10% free-memory floor.
- `halo/kernels/fused_lora.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/grad_clipping.py`: frozen-base PEFT LoRA fusion, big-chunk fused linear cross-entropy over supervised tokens, and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.

## Result

Measured on one NVIDIA H200 with 141 GiB memory on Modal Sandboxes against base commit `71fadc48426797d70e9f69a90944587dd86d839a` from clean head commit `cf76dcc582fc`. Each side ran 25 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. Geometric mean throughput across the 9 points both sides fit rose from 2,407.0 to 5,885.7 tokens/s/GPU, a gain of 2.4452x or +144.52%. Peak allocated memory dropped on every large point from 119.2-136.6 GiB down to 114.5-117.1 GiB, and `seq 32k, batch 1` fits on head at 6,189.8 tokens/s/GPU using 108.9 GiB where base OOMs. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, matched step-1 gradient norms across all 9 points, and matched `240/240` optimizer parameter updates.

The submitted tip differs from that commit in one training-path change: selective checkpointing in `halo/trainers/distributed_trainer.py` now turns on for single-rank jobs only, where it used to turn on whenever PP, EP and CP were off. Both conditions hold on this one-GPU row, so the submitted tip runs the code path measured here.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,083.7 | 2,204.1 | 2.034x | 53.6 | 66.5 |
| seq 1k, batch 16 | 2,699.2 | 7,652.0 | 2.835x | 119.2 | 114.5 |
| seq 2k, batch 1 | 2,097.6 | 4,264.7 | 2.033x | 58.0 | 83.7 |
| seq 2k, batch 8 | 2,862.5 | 7,263.3 | 2.537x | 119.2 | 114.5 |
| seq 4k, batch 1 | 2,668.1 | 7,320.4 | 2.744x | 66.7 | 117.1 |
| seq 4k, batch 5 | 2,888.5 | 7,026.5 | 2.433x | 136.6 | 115.8 |
| seq 8k, batch 1 | 2,730.0 | 6,892.5 | 2.525x | 84.2 | 115.8 |
| seq 8k, batch 2 | 2,812.8 | 6,873.1 | 2.444x | 119.2 | 114.5 |
| seq 16k, batch 1 | 2,609.2 | 6,658.2 | 2.552x | 119.2 | 114.5 |
| seq 32k, batch 1 | OOM | 6,189.8 | fits on head only | - | 108.9 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs one NVIDIA H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about 2 minutes.

## Platforms used

- Modal Sandboxes and Volume v2: ran the clean-HEAD 3-repeat `compare.py run inkling2-mini-sft-lora-1gpu` benchmark on 1x NVIDIA H200, taking about 3.3 GPU-hours and about $15 of Modal credits on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with persistent Volume v2 caching for weights, Triton kernels, and reference data.
- HuggingFace Jobs: ran earlier H200 development iterations and `cpu-upgrade` `ruff` and `pytest -m cpu` verification runs with 819 passed and 4,196 subtests passed on `cf76dcc5`.

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Accelerate `1.11.0`, and TRL `1.14.2`. No new dependencies were added.

## Limits

The Triton FlashAttention-2 kernel handles unpadded single-document causal rows with `query.shape[2] == key.shape[2]`, bf16 or fp16 inputs, and `head_dim <= 128`. Padded batches, packed multi-document rows, fp32 inputs, and KV-cache decode fall back to FlexAttention or eager attention. Dynamic short convolution falls back to eager above `head_dim` 256. Selective checkpointing uses idle VRAM up to 85% of device memory on shorter runs, requires both `seq_len` and `tokens` to stay within the calibrated envelope, updates state only on `accelerator.sync_gradients` steps, and reverts to full checkpointing near the memory cap.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
