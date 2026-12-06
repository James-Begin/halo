# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-inkling-gpu`

## What changed and why

We accelerated six training-loop bottlenecks in `thinkingmachines/Inkling-2-Mini` LoRA SFT without changing the trained update or micro-batch digests. A custom Triton FlashAttention-2 kernel (`halo/kernels/inkling2_flash_attn.py`) replaces per-row FlexAttention on unpadded single-document sequences, folding softmax sinks into the online normalizer, skipping relative-bias loads beyond `rel_extent`, and writing `d_position_bias` without atomics. Fused Triton kernels in `halo/kernels/fused_inkling2.py` and `halo/kernels/fused_glu.py` cover block/message attention residuals, static and dynamic short convolutions, dual-RMSNorm message gates, sigmoid-gated output projections, softcapped SwiGLU, and native `F.rms_norm`. Memory-aware selective checkpointing (`halo/models/selective_gc.py`) measures per-layer-call recompute bytes on step 2 and skips checkpointing on the largest safe suffix of looped layer calls, while cuBLAS `addmm_` LoRA fusion (`halo/kernels/fused_lora.py`), big-chunk fused linear cross-entropy over supervised tokens (`halo/model_loading/liger/cross_entropy.py`), and Hopper `sm_90` multi-tensor `AdamWBF16` with deferred gradient clipping cut the remaining head, adapter, and optimizer overhead.

## Result

Measured on 1× NVIDIA H200 (141 GiB) on reference row `inkling2-mini-sft-lora-1gpu`, base commit `71fadc48426797d70e9f69a90944587dd86d839a`, 25 steps, seed 42, 3 interleaved repeats per side (1 discarded warm-up launch per side). Geometric mean over the 9 points both sides fit: **2,437.8 → 5,912.1 tokens/s/GPU** (**2.4252×**, **+142.52%**), with all 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passing on every repeat.

- `seq 1k, batch 1`: 1,119.5 → 2,180.9 tokens/s/GPU (1.948×, 53.6 → 66.5 GiB)
- `seq 1k, batch 16`: 2,705.9 → 7,608.9 tokens/s/GPU (2.812×, 119.2 → 120.4 GiB)
- `seq 2k, batch 1`: 2,214.2 → 4,419.7 tokens/s/GPU (1.996×, 58.0 → 83.7 GiB)
- `seq 2k, batch 8`: 2,871.5 → 7,294.1 tokens/s/GPU (2.540×, 119.2 → 120.4 GiB)
- `seq 4k, batch 1`: 2,687.4 → 7,202.7 tokens/s/GPU (2.680×, 66.7 → 116.1 GiB)
- `seq 4k, batch 5`: 2,905.0 → 7,105.0 tokens/s/GPU (2.446×, 136.6 → 123.1 GiB)
- `seq 8k, batch 1`: 2,746.3 → 6,961.6 tokens/s/GPU (2.535×, 84.2 → 118.7 GiB)
- `seq 8k, batch 2`: 2,816.4 → 6,925.0 tokens/s/GPU (2.459×, 119.2 → 120.4 GiB)
- `seq 16k, batch 1`: 2,614.5 → 6,685.5 tokens/s/GPU (2.557×, 119.2 → 120.4 GiB)
- `seq 32k, batch 1`: base OOM → head fits at 6,158.3 tokens/s/GPU (108.9 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA H200 (measured on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`); one launch takes about 2 minutes.

## What it builds on

Nothing beyond Halo (`71fadc48426797d70e9f69a90944587dd86d839a`) and its installed libraries (PyTorch, Triton, Liger Kernel, PEFT).

## Limits

The Triton FlashAttention-2 path serves unpadded single-document causal rows (`bf16`/`fp16`, `head_dim <= 128`) and falls back to FlexAttention for padded batches, packed multi-document rows, `fp32`, and KV-cache decode. Selective checkpointing trades idle device VRAM (capped at 85% of total memory) for compute on shorter sequences and automatically falls back to full checkpointing when a batch exceeds the calibrated token count or approaches the memory limit.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-06
