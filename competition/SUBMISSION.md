# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category: `sft-step-time`
- Reference row: `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`, `lovable`
- Writeup: https://halo-optimization-atlas.lovable.app/opt-inkling
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-inkling-gpu`

## What changed

All gains come from kernel fusion and lower host dispatch overhead. Batch digests, step-1 losses, gradient norms, and all 240 optimizer updates match base `71fadc48`. Gradient checkpointing matches base (`HALO_SELECTIVE_GC=1` is opt-in and was off for every run).

### Unique to `opt-inkling` (~2,600 LOC)

- `halo/kernels/inkling2_flash_attn.py`: Triton FlashAttention-2 for unpadded single-document causal rows (`q_len == k_len`, `head_dim <= 128`). Runs all batch rows in one launch, folds softmax sinks into the online normalizer, skips relative-bias loads beyond `rel_extent`, and writes `d_position_bias` without atomics.
- `halo/kernels/fused_inkling2.py` & `halo/kernels/fused_glu.py`: fused Triton kernels for block/message attention residuals (per-block backward coefficients computed inside `dx`, removing ~1,400 small launches/step at `1024x1`), static/dynamic short convolutions, dual-RMSNorm message gates, sigmoid output gates, packed softcapped SwiGLU (`_SOFTCAPPED_SILU`), and `F.rms_norm`.
- `halo/kernels/triton_launch.py`: `@cached_launch` compiles on the first call per specialization key and invokes the compiled kernel directly thereafter (8.9 us vs. 11.4 us host time across Inkling's 26 non-autotuned kernels; +3.5% to +5.2% at batch 1).
- `halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/distributed/expert_parallel/families/inkling2.py`: wires the kernels and detects packed multi-document rows via non-consecutive `position_ids`.

### Shared Halo code (credited on `opt-hf`)

- `halo/kernels/fused_lora.py`: frozen-base PEFT LoRA via cuBLAS `addmm_` with backward `alpha` scaling (-2 launches per projection; bit-exact at scale 2).
- `halo/model_loading/liger/cross_entropy.py` & `halo/trainers/sft.py`: <= 1 GiB chunked fused linear cross-entropy over supervised tokens; unwrap model once per wrapper.
- `halo/optimizers/adamw_bf16.py` & `halo/trainers/parallelism/grad_clipping.py`: Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.
- `halo/trainers/loop/module_walks.py` & `halo/trainers/distributed_trainer.py`: pre-flattened module/parameter tuples for `model.train()`, `zero_grad()`, and `_clip_grad_norm`.
- `halo/models/selective_gc.py` & `halo/models/gradient_checkpointing.py`: opt-in selective GC (off here).

## Result

`compare.py run inkling2-mini-sft-lora-1gpu` on 1x NVIDIA H100 80GB (GCP `a3-highgpu-1g`), base `71fadc48426797d70e9f69a90944587dd86d839a`, head `d46ed93b0288`, 25 steps, seed 42, 3 interleaved repeats + 1 warm-up per side, read-only container with `--network none`.

Geometric mean over the 5 base-fitting points: **2,059.5 -> 5,037.6 tok/s/GPU (2.4460x, +144.60%)**. All 7 kit checks passed (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`); `240/240` optimizer updates matched. Head also fits `8k` and `16k` where base OOMs (not counted). Only `competition/` files were added after `d46ed93b0288`.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,337.7 | 2,173.1 | 1.625x | 53.6 | 51.2 |
| seq 1k, batch 6 | 2,362.7 | 7,495.8 | 3.173x | 75.5 | 59.0 |
| seq 2k, batch 1 | 2,077.9 | 4,298.8 | 2.069x | 58.0 | 53.2 |
| seq 2k, batch 3 | 2,419.8 | 7,159.9 | 2.959x | 75.5 | 59.0 |
| seq 4k, batch 1 | 2,331.8 | 6,470.7 | 2.775x | 66.7 | 56.4 |
| seq 8k, batch 1 | OOM | 7,041.4 | not counted | - | 62.2 |
| seq 16k, batch 1 | OOM | 7,101.5 | not counted | - | 75.1 |
| seq 32k, batch 1 | OOM | OOM | - | - | - |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

1x H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; ~1 min warm (~6 min cold with model download).

## Platforms used

- Google Cloud Compute Engine: spot `a3-highgpu-1g` (1x H100 80GB) ran the submitted 3-repeat `compare.py run`, GPU kernel tests, and `torch.profiler`/`py-spy` traces; spot `n2-standard-16` ran `pytest -m cpu`.
- Modal Sandboxes & Volume v2: H200 dev runs and earlier 3-repeat H200 benchmark (~3.3 GPU-hours, ~$15 credits) on `hopper-1.3.0`.
- HuggingFace Jobs: earlier H200 dev runs, `ruff`, and `pytest -m cpu`.
- Lovable: hosts the public writeup and source viewer at https://halo-optimization-atlas.lovable.app/opt-inkling (repo: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (Python 3.12.3, PyTorch 2.11.0+cu130, Triton 3.6.0, Liger 0.8.4, PEFT 0.22.0, Transformers 5.24.1, Accelerate 1.11.0, TRL 1.14.2). No added dependencies.

## Limits

Triton FA2 handles unpadded single-document causal rows with `q_len == k_len`, bf16/fp16, and `head_dim <= 128`; padded batches, packed multi-doc rows, fp32, and KV-cache decode fall back to FlexAttention or eager. Dynamic short conv falls back to eager above `head_dim` 256. Fused LoRA covers a frozen `nn.Linear` base with one adapter and no DoRA, and falls back to PEFT otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
