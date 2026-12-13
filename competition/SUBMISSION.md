# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `sft-step-time`, with the CPU `data-processing` and `tokenization` rows measured on the same branch
- Reference rows: `qwen3-4b-sft-1gpu` (the judged row), `qwen3-4b-data-processing-cpu16`, `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`, `lovable`
- Writeup: https://halo-optimization-atlas.lovable.app/opt-hf
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-hf-gpu`

## What changed and why

We sped up full fine-tuning of Qwen3-4B on one Hopper GPU without changing what the run trains. Micro-batch digests are identical to the base's, step-1 losses stay inside the base's band, and every optimizer step updates the same 398 parameters. The row trains without gradient checkpointing, as the base does. The branch carries a selective checkpointing mode, but it is off unless `HALO_SELECTIVE_GC=1` is set, and it was off for every number on this page.

At 1,024 tokens a step is bound by the host: the GPU waits on Python and on the launch path between kernels. From 4,096 tokens up the GPU is the bound and the matrix multiplies take most of the step. The changes below cut host time per layer, read the output head once per chunk, and run the optimizer in fewer launches.

### Full fine-tuning on one GPU

- `halo/models/attention/fa3_launch.py`: transformers' `flash_attention_3` interface calls `torch.ops.flash_attn_3.fwd` and `bwd` directly from one autograd function, which skips the Python and `torch.library` layers of `flash_attn_interface`. Calls with a mask, softcap, sinks or a paged cache go to transformers' own function. A GPU test holds the output and gradients bit-equal to transformers' under the deterministic backward. At `1024x1` this alone takes a step from 136 to 123 ms.
- `halo/models/families/qwen3.py`: the decoder layer runs its two hidden-width norms on torch's fused `F.rms_norm`. At width 2,560 it runs as fast as Liger's kernel on the GPU for about a third of the host time, and it multiplies the weight before its one rounding, so it sits nearer an fp64 norm. This takes `1024x1` from 122 to 111 ms. The MLP runs gate and up into `fused_glu_down_proj`, which recomputes the activation in `down_proj`'s backward instead of saving it.
- `halo/kernels/qk_norm_rope.py`: the attention runs its 128-wide q and k norms and RoPE as one Triton launch forward and one backward, where Liger launched two norms and a RoPE each way. It rounds where Liger's llama-mode norm and RoPE round; a GPU test holds its outputs and gradients to Liger's, and its step-1 loss at `1024x1` equals the base's to three decimals. This takes `1024x1` from 111 to 95 ms.
- `halo/model_loading/liger/cross_entropy.py` and `halo/trainers/sft.py`: big-chunk fused linear cross-entropy over the supervised tokens only. Liger's in-place Triton kernel runs per logit chunk of up to 1 GiB, so `lm_head.weight` is read once per chunk, and no `[batch, seq, vocab]` logits tensor is built.
- `halo/optimizers/adamw_bf16.py` and `halo/trainers/parallelism/grad_clipping.py`: `AdamWBF16`'s multi-tensor launch runs on Hopper `sm_90` too, and the clip coefficient goes to the optimizer instead of a separate `_foreach_mul_` pass over the gradients.

### Shared Halo training-loop code

- `halo/kernels/fused_lora.py` and `halo/kernels/fused_glu.py`: frozen-base PEFT LoRA in cuBLAS `addmm_` epilogues, with the LoRA scale folded into the backward GEMMs, for the LoRA row `qwen3-4b-sft-lora-1gpu`.
- `halo/trainers/loop/module_walks.py` and `halo/trainers/distributed_trainer.py`: transformers calls `model.train()` before every step, `model.zero_grad()` after every optimizer step and hands the clip `model.parameters()`, each a recursive walk over every submodule. The first step flattens the modules and parameters once and the three calls read those tuples; `train` returns at once when every module is already in the mode. Worth +1.9% at `seq 1k, batch 1` here and about 3% on the Inkling row.
- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: memory-aware selective checkpointing, opt-in through `HALO_SELECTIVE_GC=1` and off in every measurement here.

### CPU data processing and tokenization

- `halo/model_loading/csrc/byte_level_bpe.c` and `halo/model_loading/byte_level_bpe.py`: a C byte-level BPE encoder that is checked against the stock tokenizer for bit-identical IDs before it takes the default `tokenizer_backend="hf"` traffic.
- `halo/data/pipeline/csrc/document_packing.c` and `halo/data/pipeline/document_packing.py`: a C best-fit-decreasing document packer; packed batch digests are unchanged.
- `halo/data/preprocessed/parquet_text.py` and `halo/data/sources/parquet_pages.py`: a streaming Parquet page reader that keeps whole text columns out of Python objects.

## Result

### Full fine-tuning on 1x NVIDIA H100 (`qwen3-4b-sft-1gpu`)

Measured with `compare.py run qwen3-4b-sft-1gpu` on one NVIDIA H100 80GB HBM3, a Google Cloud `a3-highgpu-1g`. The base is commit `71fadc48426797d70e9f69a90944587dd86d839a` and the head is commit `e43bcbb5e0b5`. Each side ran 100 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. The container was set up as a judge would run it: read-only root, clone and model cache, `--network none`, a tmpfs `/tmp` and a fresh `HOME`.

Geometric mean throughput across the 7 points both sides fit rose from 15,543.3 to 17,649.4 tokens/s/GPU, a gain of 1.1355x or +13.55%, with all 7 points outside noise. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, and matched `398/398` optimizer parameter updates. The gain is largest where the host sets the step time, 1.500x at `seq 1k, batch 1` and 1.210x at `seq 2k, batch 1`, and 5 to 7% where the GPU does. The base runs out of memory at `seq 16k, batch 1` on the 80 GB card; the head fits it at 75.2 GiB, which does not count, and it holds less peak memory than the base at every point both fit.

The submitted tip adds only this page, the manifest and the three `competition/results/*.json` files to that commit.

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

### CPU data processing and tokenization on 16 pinned CPUs

Both CPU rows were measured from head commit `5dc5aa4b448f` — identical CPU data-processing and tokenization code to `e43bcbb5e0b5` (the single commit between them touches only GPU trainer module walks in `halo/trainers/`) — against the same base, with 3 interleaved repeats and one discarded warm-up launch per side. The container ran as a judge would run it: read-only root, a tmpfs `/tmp`, a fresh `HOME`, and 16 pinned AMD EPYC 9R14 CPUs on an AWS `c7a.8xlarge`. Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`, with bit-identical output digests.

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

The GPU launch needs one NVIDIA H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes about two minutes warm (~5 minutes cold with model download). The two CPU runs need 16 pinned CPUs and finish in about 12 minutes together.

## Platforms used

- Google Cloud Compute Engine: one spot `a3-highgpu-1g` (1x H100 80GB) ran the 3-repeat `compare.py run` above, the GPU tests for each change, base-against-head A/B launches, and the `torch.profiler` and `py-spy` traces behind the host-time cuts.
- Google Cloud Compute Engine: one spot `n2-standard-16` ran the full `pytest -m cpu` suite in the same image.
- AWS EC2 `c7a.8xlarge` (16 pinned AMD EPYC 9R14 CPUs): ran the two submitted 3-repeat 16-CPU `compare.py run` benchmarks (`data-processing` and `tokenization`).
- Modal Sandboxes and Volume v2: ran earlier 3-repeat 16-CPU benchmarks, Triton kernel microbenchmarks and H200 development runs, including an earlier H200 record of the LoRA row, about 8.5 GPU-hours and $38 of Modal credits.
- HuggingFace Jobs: ran earlier H200 development runs and `cpu-upgrade` `ruff` and multi-rank Gloo `pytest -m cpu` runs.
- Lovable: built and hosts the public interactive writeup, Qwen3-4B + CPU pipeline schematic, and annotated diff viewer at https://halo-optimization-atlas.lovable.app/opt-hf (source: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, FlashAttention-3 (the image's Hopper build), Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Datasets `5.0.1`, Tokenizers `0.23.1`, Accelerate `1.11.0`, PyArrow `24.0.0`, and TRL `1.14.2`. No new dependencies were added. [Gigatoken](https://github.com/marcelroed/gigatoken) (already shipped as Halo's optional `halo[gigatoken]` extra) remains the fallback encoder when the C byte-level BPE encoder does not cover a tokenizer.

## Limits

The direct FA3 launch covers bf16 and fp16 calls with matching query and value head dims and no mask, softcap, sinks or paged cache, outside `torch.compile`; every other call runs transformers' FA3 function. The hidden-width norms take torch's kernel only for a llama-mode Qwen3 or Liger RMSNorm on CUDA with no forward hook and a plain weight of the input's dtype; a sharded or hooked norm keeps its module. The fused q/k norm and RoPE needs the same of both head norms, Liger's RoPE and no KV cache; any other attention call runs the stock forward. The fused GLU path covers a plain CUDA `nn.Linear` or frozen-base LoRA `down_proj`. The C BPE encoder covers Hugging Face byte-level BPE tokenizers whose pre-tokenizer and merge table it verifies, and falls back to the stock tokenizer otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
