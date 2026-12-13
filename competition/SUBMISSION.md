# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `sft-step-time`
- Reference row: `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`, `lovable`
- Writeup: https://halo-optimization-atlas.lovable.app/opt-meta
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-meta-gpu`

## What changed and why

We sped up Muse-Glimmer-30B LoRA SFT along the CUDA forward and backward path, without changing what the run trains. Micro-batch digests are identical to the base's, step-1 losses stay inside the base's band, and every optimizer step updates the same 728 parameters. Gradient checkpointing runs as the base runs it. The branch carries a selective checkpointing mode, but it is off unless `HALO_SELECTIVE_GC=1` is set, and it was off for every number on this page.

### Primary contribution unique to `opt-meta`

- `halo/kernels/fused_muse_glimmer.py` and `halo/models/families/muse_glimmer.py`: fused Triton and CUDA forward patches covering centered `1 + w` RMSNorm, fused centered RMSNorm with residual addition, sigmoid-gated attention output multiplication, native `F.rms_norm` and fused GLU MLP. A DTensor weight or input takes the eager norm, so a tensor-parallel run never passes one to the Triton kernel.
- `halo/kernels/qk_norm_rope.py`, which extends the dense Qwen3 kernel from `opt-hf`: the weightless q/k norm, `qk_scale_factor` and RoPE as one Triton launch forward and one backward, in place of two norms, a multiply and Liger's RoPE, with the rotation skipped on the NoPE layers. It lands no further from fp64 than the launches it replaces. With FA3's direct launch below, it cuts the `seq 1k, batch 1` step by about 9%.
- `halo/kernels/fused_glu.py` and `halo/kernels/fused_lora.py`: coalesced 4-lane `Philox4x-7r` fused frozen-base PEFT LoRA and 1-pass recompute-GLU `down_proj` backward at `BLOCK=1024`, `num_warps=8`, reaching 2,929 GB/s on H200. Recomputing the GLU output and LoRA dropout mask in one pass cuts saved MLP activation memory from 3.455 to 1.726 GiB per layer on Muse-Glimmer-30B while keeping small launch-bound batches on ATen dropout below 16M and 32M elements. The LoRA scale goes into the backward GEMMs' `alpha`, which drops two launches per adapted projection; at the row's scale of 2 the gradients are bit-identical.

### Shared Halo training-loop code

The following shared files are also present in our other tracks and are credited on `opt-hf`:

- `halo/model_loading/liger/cross_entropy.py` and `halo/trainers/sft.py`: big-chunk fused linear cross-entropy over supervised tokens. The gate that picks it unwraps the model once per wrapper instead of once per step.
- `halo/optimizers/adamw_bf16.py` and `halo/trainers/parallelism/grad_clipping.py`: Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.
- `halo/models/attention/fa3_launch.py`: transformers' `flash_attention_3` interface calls FA3's CUDA ops from one autograd function, skipping the host layers of `flash_attn_interface`, bit-equal to it under the deterministic backward. It saves the unit-strided inputs it launched, so a strided query's backward works where transformers' own interface refuses it. While a profiler or test wraps `flash_attn_interface`'s entry points, calls go through them instead.
- `halo/kernels/triton_launch.py`, credited on `opt-inkling`: `@cached_launch` sends a Triton kernel's first launch per argument key through Triton and calls the compiled kernel directly after that, at about 8.9 µs of host time against Triton's 11.4 µs. Here it wraps the norm, gate, q/k norm and RoPE, GLU and LoRA-dropout kernels, worth about 5% at `seq 1k, batch 1`.
- `halo/trainers/loop/module_walks.py` and `halo/trainers/distributed_trainer.py`: transformers' per-step `model.train()`, `model.zero_grad()` and the clip's `model.parameters()` read the model's modules and parameters flattened once, instead of recursing through every submodule each step.
- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: sub-layer selective checkpointing, opt-in through `HALO_SELECTIVE_GC=1` and off in every measurement here.

## Result

Measured with `compare.py run muse-glimmer-30b-sft-lora-1gpu` on one NVIDIA H100 80GB HBM3, a Google Cloud `a3-highgpu-1g`. The base is commit `71fadc48426797d70e9f69a90944587dd86d839a` and the head is commit `7566eaa0a52f`. Each side ran 25 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. The container was set up as a judge would run it: read-only root, clone and model cache, `--network none`, a tmpfs `/tmp` and a fresh `HOME`.

Geometric mean throughput across the 5 points both sides fit rose from 2,122.0 to 3,151.9 tokens/s/GPU, a gain of 1.4853x or +48.53%. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, and matched `728/728` optimizer parameter updates. On the 80 GB card the base runs out of memory from `seq 8k, batch 1` up, so those points do not count; the head fits `8k` and `16k` and holds less peak memory than the base at every point both fit.

The submitted tip adds only this page, the manifest and `competition/results/result.json` to that commit.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,753.2 | 2,675.7 | 1.526x | 61.1 | 59.1 |
| seq 1k, batch 6 | 2,297.7 | 3,398.4 | 1.479x | 78.0 | 64.0 |
| seq 2k, batch 1 | 2,070.8 | 3,128.1 | 1.511x | 64.4 | 60.5 |
| seq 2k, batch 3 | 2,282.5 | 3,364.5 | 1.474x | 78.0 | 64.0 |
| seq 4k, batch 1 | 2,259.8 | 3,250.3 | 1.438x | 71.2 | 62.5 |
| seq 8k, batch 1 | OOM | 3,315.3 | not counted | - | 65.7 |
| seq 16k, batch 1 | OOM | 3,263.9 | not counted | - | 73.8 |
| seq 32k, batch 1 | OOM | OOM | - | - | - |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs one NVIDIA H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about a minute warm (~9 minutes cold with 30B model download).

## Platforms used

- Google Cloud Compute Engine: one spot `a3-highgpu-1g` (1x H100 80GB) ran the 3-repeat `compare.py run` above, the GPU tests for each kernel change, base-against-head A/B launches and the `torch.profiler` traces behind the launch cuts.
- Google Cloud Compute Engine: one spot `n2-standard-16` ran the full `pytest -m cpu` suite of the submitted code in the same image.
- Modal Sandboxes and Volume v2: ran H200 Triton microbenchmarks for coalesced `Philox4x-7r` dropout and fused GLU-down backward, exact-mask fp32 parity tests with max error at or below 2.24e-07, memory calibration previews, and the earlier 3-repeat H200 benchmark, about 3.7 GPU-hours and $17 of Modal credits in all.
- HuggingFace Jobs: ran earlier H200 development sweeps and `cpu-upgrade` `ruff` and `pytest -m cpu` runs.
- Lovable: built and hosts the public interactive writeup, Muse-Glimmer-30B architecture schematic, and annotated diff viewer at https://halo-optimization-atlas.lovable.app/opt-meta (source: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Accelerate `1.11.0`, and TRL `1.14.2`. No new dependencies were added.

## Limits

The Muse Glimmer patches run on CUDA and fall back to upstream Python modules on CPU. Coalesced `Philox4x-7r` recomputation activates on CUDA above launch-bound element thresholds of 16M for linear LoRA and 32M for GLU-down and falls back to ATen dropout below them. The fused LoRA path covers a frozen `nn.Linear` base with one active adapter and no DoRA, and falls back to PEFT's own forward otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
