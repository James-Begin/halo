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

## What changed

CUDA forward and backward fusion plus seed-only dropout recomputation for Muse-Glimmer-30B LoRA SFT. Batch digests, step-1 losses, and all 728 optimizer updates match base `71fadc48`. Gradient checkpointing matches base (`HALO_SELECTIVE_GC=1` is opt-in and was off for every run).

### Unique to `opt-meta`

- `halo/kernels/fused_muse_glimmer.py` & `halo/models/families/muse_glimmer.py`: Triton kernels for centered `(1 + w)` RMSNorm, fused centered RMSNorm + residual add, sigmoid-gated attention output multiply, and native `F.rms_norm`. DTensor weights or inputs fall back to eager norm.
- `halo/kernels/qk_norm_rope.py`: extends the Qwen3 kernel to weightless q/k norm + `qk_scale_factor` + RoPE in one launch each way, skipping rotation on NoPE layers. With direct FA3 launch below, cuts `1k x1` step time by ~9%.
- `halo/kernels/fused_glu.py` & `halo/kernels/fused_lora.py`: coalesced 4-lane `Philox4x-7r` frozen-base LoRA and 1-pass recompute-GLU `down_proj` backward (`BLOCK=1024`, `num_warps=8`, 2,929 GB/s on H200). Halves saved MLP activation memory from 3.455 to 1.726 GiB/layer; keeps ATen dropout below 16M (linear) and 32M (GLU-down) elements. Backward GEMM `alpha` carries the LoRA scale (-2 launches per projection).

### Shared Halo code

- Credited on `opt-hf`: `halo/models/attention/fa3_launch.py` (direct `torch.ops.flash_attn_3` autograd bridge), `halo/model_loading/liger/cross_entropy.py` & `halo/trainers/sft.py` (<= 1 GiB chunked fused linear CE), `halo/optimizers/adamw_bf16.py` & `halo/trainers/parallelism/grad_clipping.py` (`sm_90` multi-tensor AdamWBF16 + deferred clip), `halo/trainers/loop/module_walks.py` & `halo/trainers/distributed_trainer.py` (flat module/parameter walks), `halo/models/selective_gc.py` (opt-in, off here).
- Credited on `opt-inkling`: `halo/kernels/triton_launch.py` (`@cached_launch` wrapper on norm, gate, QK-norm/RoPE, GLU, and dropout kernels; ~5% at `1k x1`).

## Result

`compare.py run muse-glimmer-30b-sft-lora-1gpu` on 1x NVIDIA H100 80GB (GCP `a3-highgpu-1g`), base `71fadc48426797d70e9f69a90944587dd86d839a`, head `7566eaa0a52f`, 25 steps, seed 42, 3 interleaved repeats + 1 warm-up per side, read-only container with `--network none`.

Geometric mean over the 5 base-fitting points: **2,122.0 -> 3,151.9 tok/s/GPU (1.4853x, +48.53%)**. All 7 kit checks passed; `728/728` optimizer updates matched. Head also fits `8k` and `16k` where base OOMs (not counted). Only `competition/` files were added after `7566eaa0a52f`.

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

1x H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; ~1 min warm (~9 min cold with 30B model download).

## Platforms used

- Google Cloud Compute Engine: spot `a3-highgpu-1g` (1x H100 80GB) ran the submitted 3-repeat `compare.py run`, GPU kernel tests, and `torch.profiler` traces; spot `n2-standard-16` ran `pytest -m cpu`.
- Modal Sandboxes & Volume v2: H200 `Philox4x-7r` microbenchmarks, exact-mask fp32 parity tests (max err <= 2.24e-07), and earlier 3-repeat H200 benchmark (~3.7 GPU-hours, ~$17 credits).
- HuggingFace Jobs: earlier H200 dev sweeps, `ruff`, and `pytest -m cpu`.
- Lovable: hosts the public writeup and source viewer at https://halo-optimization-atlas.lovable.app/opt-meta (repo: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (Python 3.12.3, PyTorch 2.11.0+cu130, Triton 3.6.0, Liger 0.8.4, PEFT 0.22.0, Transformers 5.24.1, Accelerate 1.11.0, TRL 1.14.2). No added dependencies.

## Limits

Muse-Glimmer kernels run on CUDA and fall back to upstream Python modules on CPU or DTensor inputs. `Philox4x-7r` recomputation activates on CUDA at >= 16M elements (linear LoRA) and >= 32M (GLU-down), keeping ATen dropout below those thresholds. Fused LoRA covers a frozen `nn.Linear` base with one adapter and no DoRA, and falls back to PEFT otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
