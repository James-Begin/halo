# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `sft-step-time` (plus companion 16-CPU `data-processing` and `tokenization` rows on the same branch)
- Reference rows: `qwen3-4b-sft-1gpu` (judged row), `qwen3-4b-data-processing-cpu16`, `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`, `lovable`
- Writeup: https://halo-optimization-atlas.lovable.app/opt-hf
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-hf-gpu`

## What changed

At 1k-2k tokens, Qwen3-4B full SFT on 1x H100 is host-bound; from 4k up it is GEMM-bound. These changes cut per-layer host overhead, avoid full logits materialization, and batch optimizer steps. Batch digests, step-1 losses, and all 398 optimizer updates match base `71fadc48`. Gradient checkpointing stays off as configured (`HALO_SELECTIVE_GC=1` was off).

### GPU full fine-tuning (`qwen3-4b-sft-1gpu`)

- `halo/models/attention/fa3_launch.py`: calls `torch.ops.flash_attn_3.fwd` and `.bwd` from one autograd function, skipping `flash_attn_interface` Python/dispatcher layers. Bit-equal under deterministic backward (`1024x1`: 136 -> 123 ms).
- `halo/models/families/qwen3.py`: uses native `F.rms_norm` for the two width-2,560 norms (`1024x1`: 122 -> 111 ms) and `fused_glu_down_proj` to recompute SiLU*up in backward instead of saving 36 uncheckpointed activations.
- `halo/kernels/qk_norm_rope.py`: fuses 128-wide q/k norm and RoPE into one Triton launch each way with Liger's llama-mode rounding (`1024x1`: 111 -> 95 ms).
- `halo/model_loading/liger/cross_entropy.py` & `halo/trainers/sft.py`: <= 1 GiB chunked fused linear CE over supervised tokens only; no `[batch, seq, vocab]` logits tensor.
- `halo/optimizers/adamw_bf16.py` & `halo/trainers/parallelism/grad_clipping.py`: Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.
- `halo/trainers/loop/module_walks.py` & `halo/trainers/distributed_trainer.py`: pre-flattened module/parameter tuples for `model.train()`, `zero_grad()`, and `_clip_grad_norm` (+1.9% at `1k x1`).
- `halo/kernels/fused_lora.py`, `halo/kernels/fused_glu.py`, `halo/models/selective_gc.py`: shared LoRA `addmm_` path (for LoRA rows) and opt-in selective GC (off here).

### CPU data processing and tokenization

- `halo/model_loading/csrc/byte_level_bpe.c` & `halo/model_loading/byte_level_bpe.py`: multi-threaded C byte-level BPE encoder, probe-verified against Hugging Face Tokenizers before replacing default `tokenizer_backend="hf"`.
- `halo/data/pipeline/csrc/document_packing.c` & `halo/data/pipeline/document_packing.py`: 93-line C best-fit-decreasing packer with bit-identical digests.
- `halo/data/preprocessed/parquet_text.py` & `halo/data/sources/parquet_pages.py`: parallel streaming Parquet page reader writing Arrow shards directly.

## Result

### 1x NVIDIA H100 (`qwen3-4b-sft-1gpu`)

`compare.py run qwen3-4b-sft-1gpu` on GCP `a3-highgpu-1g` (1x H100 80GB), base `71fadc48426797d70e9f69a90944587dd86d839a`, head `e43bcbb5e0b5`, 100 steps, seed 42, 3 interleaved repeats + 1 warm-up per side, read-only container with `--network none`.

Geometric mean over the 7 base-fitting points: **15,543.3 -> 17,649.4 tok/s/GPU (1.1355x, +13.55%)**, all 7 points outside noise, 7/7 kit checks passed, `398/398` updates matched. Peak host-bound gains: 1.500x at `1k x1` and 1.210x at `2k x1`. Head fits `16k x1` at 75.2 GiB where base OOMs (not counted). Only `competition/` files were added after `e43bcbb5e0b5`.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 7,903.4 | 11,856.9 | 1.500x | 31.5 | 30.8 |
| seq 1k, batch 12 | 20,663.5 | 21,952.2 | 1.062x | 78.4 | 62.7 |
| seq 2k, batch 1 | 13,545.2 | 16,393.8 | 1.210x | 31.8 | 30.8 |
| seq 2k, batch 6 | 19,961.4 | 21,152.2 | 1.060x | 78.4 | 62.7 |
| seq 4k, batch 1 | 16,496.1 | 17,738.1 | 1.075x | 41.1 | 37.8 |
| seq 4k, batch 3 | 18,725.9 | 19,769.9 | 1.056x | 78.4 | 62.7 |
| seq 8k, batch 1 | 16,068.8 | 16,854.6 | 1.049x | 59.8 | 50.2 |
| seq 16k, batch 1 | OOM | 14,331.4 | not counted | - | 75.2 |
| seq 32k, batch 1 | OOM | OOM | - | - | - |

### 16 pinned CPUs (AWS `c7a.8xlarge`, AMD EPYC 9R14)

Measured at head `5dc5aa4b448f` (identical CPU code to `e43bcbb5e0b5`; the sole commit between them touches only GPU trainer walks in `halo/trainers/`), 3 interleaved cold repeats + 1 warm-up per side, 4/4 checks passed, bit-identical digests.

| Reference Row | Base | Head | Speedup | Artifact |
|---|---:|---:|---:|---|
| `qwen3-4b-data-processing-cpu16` | 3,135.8 rows/s | 210,970.5 rows/s | 67.278x (+6,627.8%) | `competition/results/data-processing-result.json` |
| `qwen3-4b-tokenization-cpu16` | 3,577,451.5 text-tok/s | 57,261,762.3 text-tok/s | 16.006x (+1,500.6%) | `competition/results/tokenization-result.json` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 1024x1
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

GPU launch: 1x H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, ~2 min warm (~5 min cold with download). CPU pair: 16 pinned CPUs, ~12 min combined.

## Platforms used

- Google Cloud Compute Engine: spot `a3-highgpu-1g` (1x H100 80GB) ran the submitted 3-repeat GPU `compare.py run`, kernel tests, and `torch.profiler`/`py-spy` traces; spot `n2-standard-16` ran `pytest -m cpu`.
- AWS EC2 `c7a.8xlarge` (16 pinned AMD EPYC 9R14 CPUs): ran the two submitted 3-repeat CPU `compare.py run` benchmarks.
- Modal Sandboxes & Volume v2: earlier 3-repeat 16-CPU benchmarks, Triton microbenchmarks, and H200 dev runs (~8.5 GPU-hours, ~$38 credits).
- HuggingFace Jobs: earlier H200 dev runs, `ruff`, and multi-rank Gloo `pytest -m cpu`.
- Lovable: hosts the public writeup and source viewer at https://halo-optimization-atlas.lovable.app/opt-hf (repo: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (Python 3.12.3, PyTorch 2.11.0+cu130, Triton 3.6.0, FlashAttention-3, Liger 0.8.4, PEFT 0.22.0, Transformers 5.24.1, Datasets 5.0.1, Tokenizers 0.23.1, Accelerate 1.11.0, PyArrow 24.0.0, TRL 1.14.2). No added dependencies. [Gigatoken](https://github.com/marcelroed/gigatoken) (`halo[gigatoken]`) remains the fallback encoder for uncovered tokenizers.

## Limits

Direct FA3 covers bf16/fp16 calls with matching Q/V head dims and no mask, softcap, sinks, or paged cache, outside `torch.compile`; all other calls run transformers' FA3. Hidden-width `F.rms_norm` and fused q/k norm + RoPE require llama-mode CUDA norms with plain matching-dtype weights, no hooks, and no KV cache. Recompute-GLU covers plain CUDA `nn.Linear` or frozen-base LoRA `down_proj`. C BPE covers verified HF byte-level BPE tokenizers and falls back to stock HF/Gigatoken otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
