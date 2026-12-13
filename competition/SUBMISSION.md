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

## What changed and why

We sped up Inkling-2-Mini LoRA SFT with kernels and fewer launches, without changing what the run trains. Micro-batch digests are identical to the base's, step-1 losses stay inside the base's band, step-1 gradient norms match, and every optimizer step updates the same 240 parameters. Gradient checkpointing runs as the base runs it. The branch carries a selective checkpointing mode, but it is off unless `HALO_SELECTIVE_GC=1` is set, and it was off for every number on this page.

### Primary contribution unique to `opt-inkling`

About 2,600 lines of Inkling-2-specific code carry the speedup:

- `halo/kernels/inkling2_flash_attn.py`: custom Triton FlashAttention-2 kernel for unpadded single-document sequences with matching query and key lengths. It processes all batch rows in one launch, folds softmax sinks directly into the online normalizer, skips relative-bias loads outside `rel_extent`, and writes `d_position_bias` without atomics.
- `halo/kernels/fused_inkling2.py` and `halo/kernels/fused_glu.py`: fused Triton kernels for Inkling-2 block and message attention residuals, static and dynamic short convolutions with eager fallback above `head_dim` 256, dual-RMSNorm message gates, sigmoid-gated output projections, softcapped SwiGLU, and native `F.rms_norm`. The attention residuals' backward derives its per-block coefficients inside its `dx` kernel, which removes about 1,400 small launches per step at `1024x1`, where the CPU sets the step time.
- `halo/kernels/triton_launch.py`: `@cached_launch` sends a Triton kernel's first launch per argument key through Triton, which compiles it as usual, and calls the compiled kernel directly after that. Triton's own path binds, specializes and hashes every argument and builds hook metadata on each call, about 11.4 µs of host time against 8.9 µs. The key holds every constexpr value, launch option, tensor dtype and alignment and int class Triton specializes on. Inkling's 26 non-autotuned kernels run through it, worth 3.5% to 5.2% at batch 1.
- `halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`, and `halo/distributed/expert_parallel/families/inkling2.py`: wire the Inkling-2 kernels into the model and detect packed multi-document rows from non-consecutive `position_ids`.

### Shared Halo training-loop code

The following shared files are also present in our other tracks and are credited on `opt-hf`:

- `halo/kernels/fused_lora.py`: frozen-base PEFT LoRA in cuBLAS `addmm_` epilogues. The LoRA scale rides in the backward GEMMs' `alpha`, which drops two launches per adapted projection; at the row's scale of 2 the gradients are bit-identical.
- `halo/model_loading/liger/cross_entropy.py` and `halo/trainers/sft.py`: big-chunk fused linear cross-entropy over supervised tokens. The gate that picks it unwraps the model once per wrapper instead of once per step.
- `halo/optimizers/adamw_bf16.py` and `halo/trainers/parallelism/grad_clipping.py`: Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.
- `halo/trainers/loop/module_walks.py` and `halo/trainers/distributed_trainer.py`: transformers' per-step `model.train()`, `model.zero_grad()` and the clip's `model.parameters()` read the model's modules and parameters flattened once, instead of recursing through every submodule each step.
- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: memory-aware selective checkpointing, opt-in through `HALO_SELECTIVE_GC=1` and off in every measurement here.

## Result

Measured with `compare.py run inkling2-mini-sft-lora-1gpu` on one NVIDIA H100 80GB HBM3, a Google Cloud `a3-highgpu-1g`. The base is commit `71fadc48426797d70e9f69a90944587dd86d839a` and the head is commit `d46ed93b0288`. Each side ran 25 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. The container was set up as a judge would run it: read-only root, clone and model cache, `--network none`, a tmpfs `/tmp` and a fresh `HOME`.

Geometric mean throughput across the 5 points both sides fit rose from 2,059.5 to 5,037.6 tokens/s/GPU, a gain of 2.4460x or +144.60%. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, and matched `240/240` optimizer parameter updates. On the 80 GB card the base runs out of memory from `seq 8k, batch 1` up, so those points do not count; the head fits `8k` and `16k` and holds less peak memory than the base at every point both fit.

The submitted tip adds only this page, the manifest and `competition/results/result.json` to that commit.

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

Needs one NVIDIA H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; one launch takes about a minute warm (~6 minutes cold with model download).

## Platforms used

- Google Cloud Compute Engine: one spot `a3-highgpu-1g` (1x H100 80GB) ran the 3-repeat `compare.py run` above, the GPU tests for each kernel change, base-against-head A/B launches and the `torch.profiler` and `py-spy` traces behind the launch cuts.
- Google Cloud Compute Engine: one spot `n2-standard-16` ran the full `pytest -m cpu` suite of the submitted code in the same image.
- Modal Sandboxes and Volume v2: ran H200 development runs and the earlier 3-repeat H200 benchmark, which took about 3.3 GPU-hours and $15 of Modal credits on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- HuggingFace Jobs: ran earlier H200 development iterations and `cpu-upgrade` `ruff` and `pytest -m cpu` runs.
- Lovable: built and hosts the public interactive writeup, Inkling-2 architecture schematic, and annotated diff viewer at https://halo-optimization-atlas.lovable.app/opt-inkling (source: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Accelerate `1.11.0`, and TRL `1.14.2`. No new dependencies were added.

## Limits

The Triton FlashAttention-2 kernel handles unpadded single-document causal rows with `query.shape[2] == key.shape[2]`, bf16 or fp16 inputs, and `head_dim <= 128`. Padded batches, packed multi-document rows, fp32 inputs, and KV-cache decode fall back to FlexAttention or eager attention. Dynamic short convolution falls back to eager above `head_dim` 256. The fused LoRA path covers a frozen `nn.Linear` base with one active adapter and no DoRA, and falls back to PEFT's own forward otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
