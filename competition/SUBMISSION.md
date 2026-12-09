# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `sft-step-time` (with combined CPU `data-processing` and `tokenization` artifacts on the same commit)
- Reference rows: `qwen3-4b-sft-lora-1gpu`, `qwen3-4b-data-processing-cpu16`, `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-hf-gpu`

## What changed and why

This branch is our flagship home for optimizations to the Hugging Face library layers inside Halo across `transformers`, `peft`, `accelerate`, `tokenizers`, and `datasets`, verified on both GPU LoRA SFT and 16-CPU dataset preparation from the exact same commit `85dd480c`.

### GPU SFT stack for `transformers`, `peft`, and `accelerate`

- `halo/models/families/qwen3.py`: dense Qwen3 CUDA patches for in-place `LigerRMSNormFunction`, fused GLU MLP, and fused Liger RoPE when Liger is disabled, with exact upstream forward checks so `use_liger_kernel: true` stays safe, mixed-precision dtype guards, and an upstream CPU RoPE fallback.
- `halo/kernels/fused_lora.py` and `halo/kernels/fused_glu.py`: coalesced 4-lane `Philox4x-7r` fused frozen-base PEFT LoRA and 1-pass recompute-GLU `down_proj` backward running at 2,929 GB/s on H200. Recomputing the GLU activation and dropout mask in one pass halves saved MLP activation memory from 5.430 to 2.711 GiB per layer on Qwen3-4B while keeping small launch-bound batches on ATen dropout below 16M and 32M elements.
- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: exact-`attn_bytes` bidirectional 3-tier sub-layer selective checkpointing across `full-skip`, `attn-only`, `mlp-only`, and full checkpointing. At 65,536 tokens per step, it automatically picks `attn-only` or `mlp-only` to keep peak memory at 111.2-115.7 GiB with variable `seq_len` and `gradient_accumulation_steps` guards.
- `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/grad_clipping.py`: big-chunk fused linear cross-entropy over supervised tokens without full logit materialization, out-of-place backward gradient scaling for `retain_graph` safety, and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping.

### CPU data-processing and tokenization stack for `tokenizers` and `datasets`

- `halo/model_loading/csrc/byte_level_bpe.c` and `halo/model_loading/byte_level_bpe.py`: compiled C byte-level BPE tokenizer with 2x hash-table load sizing, strict malformed-JSON merge fallback, and bit-identical token ID verification before routing default `tokenizer_backend="hf"` traffic through the native backend.
- `halo/data/pipeline/csrc/document_packing.c` and `halo/data/pipeline/document_packing.py`: compiled C best-fit-decreasing document packer with thread-safe reader management and zero change to packed batch digests.
- `halo/data/preprocessed/parquet_text.py` and `halo/data/sources/parquet_pages.py`: streaming Parquet page decoder and lock-guarded reader context that avoids loading whole text columns into Python objects while preserving `coordinated_map` monkeypatch seams.

## Results

All three reference rows were measured on Modal Sandboxes against base commit `71fadc48426797d70e9f69a90944587dd86d839a` from clean head commit `85dd480cd2a8`, with 3 interleaved repeats and one discarded warm-up launch per side.

The submitted tip differs from that commit in four places, none on the path these rows measured. Selective checkpointing in `halo/trainers/distributed_trainer.py` now turns on for single-rank jobs only, which holds on the one-GPU row either way. The C encoder library loads from a memfd when `/tmp` is mounted noexec, and `awkward` became an optional import. A CPU test now pins its Mistral tokenizer revision itself instead of in `tests/common`, so the kit's files match the base. Both CPU rows were rerun at the tip on Dec 8 in a `--read-only --tmpfs /tmp` container on 16 pinned AMD EPYC 9R14 CPUs and passed every check, at 66.2x and 15.6x.

### GPU SFT on 1x NVIDIA H200 (`qwen3-4b-sft-lora-1gpu`)

Geometric mean throughput across all 12 reference points rose from 9,340.2 to 13,296.9 tokens/s/GPU, a gain of 1.4236x or +42.36%, with 12 of 12 points outside noise. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, matched `504/504` optimizer parameter updates, and held peak memory to 111.2-115.7 GiB across all large points. Full dense SFT with `use_liger_kernel: true` was also smoke-tested on H200 at `4096x4` with clean convergence.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 2,345.9 | 4,291.2 | 1.829x | 9.3 | 14.4 |
| seq 1k, batch 32 | 16,036.3 | 24,680.0 | 1.539x | 42.1 | 111.2 |
| seq 2k, batch 1 | 4,624.2 | 7,960.7 | 1.722x | 10.4 | 19.8 |
| seq 2k, batch 32 | 15,879.4 | 20,547.8 | 1.294x | 75.8 | 115.3 |
| seq 4k, batch 1 | 10,230.5 | 17,097.0 | 1.671x | 12.5 | 26.8 |
| seq 4k, batch 16 | 14,811.1 | 18,763.1 | 1.267x | 75.8 | 115.3 |
| seq 8k, batch 1 | 11,956.9 | 17,680.0 | 1.479x | 16.7 | 35.5 |
| seq 8k, batch 8 | 13,131.3 | 16,150.5 | 1.230x | 75.8 | 115.3 |
| seq 16k, batch 1 | 10,374.5 | 14,786.8 | 1.425x | 25.2 | 60.8 |
| seq 16k, batch 4 | 10,687.8 | 12,871.1 | 1.204x | 75.8 | 115.7 |
| seq 32k, batch 1 | 7,744.1 | 10,710.3 | 1.383x | 42.1 | 111.2 |
| seq 32k, batch 2 | 7,812.2 | 9,444.5 | 1.209x | 75.8 | 115.7 |

### CPU data processing and tokenization on 16 pinned CPUs

Both CPU rows passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch` on every repeat with bit-identical output digests:

| Reference Row | Base | Head | Speedup | Artifact |
|---|---:|---:|---:|---|
| `qwen3-4b-data-processing-cpu16` | 3,312.9 rows/s | 141,242.9 rows/s | 42.634x (+4,163.4%) | `competition/results/data-processing-result.json` |
| `qwen3-4b-tokenization-cpu16` | 3,832,639.6 text-tok/s | 48,365,776.9 text-tok/s | 12.619x (+1,161.9%) | `competition/results/tokenization-result.json` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

The GPU measure launch needs one NVIDIA H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes about 2 minutes; the two CPU runs need 16 pinned CPUs and finish in about 12 minutes combined.

## Platforms used

- Modal Sandboxes and Volume v2: ran Triton kernel microbenchmarks, exact-mask fp32 parity tests, the clean-HEAD 3-repeat H200 `qwen3-4b-sft-lora-1gpu` benchmark using local NVMe staging for about 8.5 GPU-hours and about $38 of Modal credits, both 3-repeat 16-CPU `data-processing` and `tokenization` benchmarks in 12 minutes for under $0.50, and the non-Gloo `pytest -m cpu` sweep with 7,486 passed and 538 subtests passed.
- HuggingFace Jobs: ran earlier H200 development runs plus `cpu-upgrade` `ruff` and multi-rank Gloo `pytest -m cpu` verification on `85dd480c` with 1,695 trainer and regression tests passed and 480 multi-rank Gloo tests passed.

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Datasets `5.0.1`, Tokenizers `0.23.1`, Accelerate `1.11.0`, PyArrow `24.0.0`, and TRL `1.14.2`. No new dependencies were added.

## Limits

Dense Qwen3 patches run on CUDA when activation and weight dtypes match and fall back to upstream `transformers` on CPU or when Liger already replaces the module. Coalesced `Philox4x-7r` recomputation activates on CUDA above launch-bound element thresholds of 16M for linear LoRA and 32M for GLU-down and falls back to ATen dropout below them. Sub-layer selective checkpointing caps VRAM at 85% of device memory with an 88% hard cap and 10% free-memory floor, gates skipping on both `seq_len` and `tokens`, and updates state only on `accelerator.sync_gradients` steps. The C BPE tokenizer covers Hugging Face byte-level BPE tokenizers with verified pre-tokenizer and merge-table compatibility and falls back to the stock Rust/HF tokenizer for unsupported regexes or non-BPE models.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
