# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `sft-step-time`, with the CPU `data-processing` and `tokenization` rows measured on the same branch
- Reference rows: `qwen3-4b-sft-1gpu` (the judged row), `qwen3-4b-data-processing-cpu16`, `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`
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
- `halo/models/selective_gc.py` and `halo/models/gradient_checkpointing.py`: memory-aware selective checkpointing, opt-in through `HALO_SELECTIVE_GC=1` and off in every measurement here.

### CPU data processing and tokenization

- `halo/model_loading/csrc/byte_level_bpe.c` and `halo/model_loading/byte_level_bpe.py`: a C byte-level BPE encoder that is checked against the stock tokenizer for bit-identical IDs before it takes the default `tokenizer_backend="hf"` traffic.
- `halo/data/pipeline/csrc/document_packing.c` and `halo/data/pipeline/document_packing.py`: a C best-fit-decreasing document packer; packed batch digests are unchanged.
- `halo/data/preprocessed/parquet_text.py` and `halo/data/sources/parquet_pages.py`: a streaming Parquet page reader that keeps whole text columns out of Python objects.

## Result

### Full fine-tuning on 1x NVIDIA H100 (`qwen3-4b-sft-1gpu`)

Measured with `compare.py run qwen3-4b-sft-1gpu` on one NVIDIA H100 80GB HBM3, a Google Cloud `a3-highgpu-1g`. The base is commit `71fadc48426797d70e9f69a90944587dd86d839a` and the head is commit `3f8e5cd255e4`. Each side ran 100 steps at seed 42 across 3 interleaved repeats with one discarded warm-up launch per side. The container was set up as a judge would run it: read-only root, clone and model cache, `--network none`, a tmpfs `/tmp` and a fresh `HOME`.

Geometric mean throughput across the 7 points both sides fit rose from 14,891.1 to 17,121.2 tokens/s/GPU, a gain of 1.1498x or +14.98%, with all 7 points outside noise. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, and matched `398/398` optimizer parameter updates. The gain is largest where the host sets the step time, 1.587x at `seq 1k, batch 1` and 1.246x at `seq 2k, batch 1`, and 5 to 7% where the GPU does. The base runs out of memory at `seq 16k, batch 1` on the 80 GB card; the head fits it at 75.2 GiB, which does not count, and it holds less peak memory than the base at every point both fit.

The submitted tip adds only this page, the manifest and `competition/results/result.json` to that commit. One base launch of the run lost its GPU when the VM's daily apt job reloaded systemd; that launch was rerun and the run resumed from the launches already finished, as `compare.py` allows.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 6,837.9 | 10,853.4 | 1.587x | 31.5 | 30.8 |
| seq 1k, batch 12 | 20,316.1 | 21,621.3 | 1.064x | 78.4 | 62.7 |
| seq 2k, batch 1 | 12,743.9 | 15,879.8 | 1.246x | 31.8 | 30.8 |
| seq 2k, batch 6 | 19,595.1 | 20,844.9 | 1.064x | 78.4 | 62.7 |
| seq 4k, batch 1 | 16,103.4 | 17,222.3 | 1.069x | 41.1 | 37.8 |
| seq 4k, batch 3 | 18,425.9 | 19,485.4 | 1.058x | 78.4 | 62.7 |
| seq 8k, batch 1 | 15,773.9 | 16,544.2 | 1.049x | 59.8 | 50.2 |
| seq 16k, batch 1 | OOM | 14,134.5 | not counted | - | 75.2 |
| seq 32k, batch 1 | OOM | OOM | - | - | - |

### CPU data processing and tokenization on 16 pinned CPUs

Both CPU rows were measured on Modal Sandboxes from head commit `85dd480cd2a8` against the same base, with 3 interleaved repeats and one discarded warm-up launch per side. Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`, with bit-identical output digests. Since that commit the C encoder library loads from a memfd when `/tmp` is mounted noexec, and `awkward` became an optional import. Both rows were rerun with those changes on Dec 8, in a `--read-only --tmpfs /tmp` container on 16 pinned AMD EPYC 9R14 CPUs, and passed every check, at 66.2x and 15.6x.

| Reference Row | Base | Head | Speedup | Artifact |
|---|---:|---:|---:|---|
| `qwen3-4b-data-processing-cpu16` | 3,312.9 rows/s | 141,242.9 rows/s | 42.634x (+4,163.4%) | `competition/results/data-processing-result.json` |
| `qwen3-4b-tokenization-cpu16` | 3,832,639.6 text-tok/s | 48,365,776.9 text-tok/s | 12.619x (+1,161.9%) | `competition/results/tokenization-result.json` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 1024x1
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
```

The GPU launch needs one NVIDIA H100 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and takes about two minutes. The two CPU runs need 16 pinned CPUs and finish in about 12 minutes together.

## Platforms used

- Google Cloud Compute Engine: one spot `a3-highgpu-1g` (1x H100 80GB) ran the 3-repeat `compare.py run` above, the GPU tests for each change, base-against-head A/B launches, and the `torch.profiler` and `py-spy` traces behind the host-time cuts.
- Google Cloud Compute Engine: one spot `n2-standard-16` ran the full `pytest -m cpu` suite in the same image.
- Modal Sandboxes and Volume v2: ran the two 3-repeat 16-CPU benchmarks, Triton kernel microbenchmarks and H200 development runs, including an earlier H200 record of the LoRA row, about 8.5 GPU-hours and $38 of Modal credits.
- HuggingFace Jobs: ran earlier H200 development runs and `cpu-upgrade` `ruff` and multi-rank Gloo `pytest -m cpu` runs.

## What it builds on

Halo `71fadc48426797d70e9f69a90944587dd86d839a` and the packages pre-installed in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: Python `3.12.3`, PyTorch `2.11.0+cu130`, Triton `3.6.0`, FlashAttention-3 (the image's Hopper build), Liger Kernel `0.8.4`, PEFT `0.22.0`, Transformers `5.24.1`, Datasets `5.0.1`, Tokenizers `0.23.1`, Accelerate `1.11.0`, PyArrow `24.0.0`, and TRL `1.14.2`. No new dependencies were added.

## Limits

The direct FA3 launch covers bf16 and fp16 calls with matching query and value head dims and no mask, softcap, sinks or paged cache, outside `torch.compile`; every other call runs transformers' FA3 function. The hidden-width norms take torch's kernel only for a llama-mode Qwen3 or Liger RMSNorm on CUDA with no forward hook and a plain weight of the input's dtype; a sharded or hooked norm keeps its module. The fused q/k norm and RoPE needs the same of both head norms, Liger's RoPE and no KV cache; any other attention call runs the stock forward. The fused GLU path covers a plain CUDA `nn.Linear` or frozen-base LoRA `down_proj`. The C BPE encoder covers Hugging Face byte-level BPE tokenizers whose pre-tokenizer and merge table it verifies, and falls back to the stock tokenizer otherwise.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-08
