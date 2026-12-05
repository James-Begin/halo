# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @James-Begin
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

A packed raw-text bake of a local Parquet string column now streams it instead of going through a `datasets` map
(`halo/data/preprocessed/parquet_text.py`). Independent groups of Parquet pages, or runs of row groups, decode in
parallel (`halo/data/sources/parquet_pages.py`). Nemotron's `tokenizer.json` loads into Halo's own byte-level BPE
encoder, plain C that `gcc` compiles in the background at import into a fresh temporary directory
(`halo/model_loading/byte_level_bpe.py`, `csrc/byte_level_bpe.c`): it reads the vocabulary and merges in about 75 ms
with the GIL released, where Gigatoken's loader holds the GIL for over 250 ms, and encodes on 16 threads. Meanwhile a
child process builds the Hugging Face tokenizer to check the IDs before the bake is published
(`halo/model_loading/tokenizer_file.py`); any other tokenizer, or a host without a C compiler, keeps Gigatoken. A
best-fit-decreasing packer in TRL's order, also in C where a compiler exists (`halo/data/pipeline/document_packing.py`,
`csrc/document_packing.c`), writes packed Arrow batches in source order, and that file becomes the artifact without a
second write. `HALO_RAW_TEXT_GIGATOKEN=1` selects this path for raw-text bakes. Packed rows and token IDs are the same
as the base's.

## Result

Rows per second over the whole pinned FineWeb-Edu sample, Nemotron 3.5 Lightning's tokenizer, 4,096-token BFD packing,
16 pinned CPUs on an AMD EPYC 9R14 (AWS c7a.8xlarge), CPU only, 3 interleaved cold repeats per side after a
discarded warm-up, no seed (deterministic):

- whole sample: 3442.2 rows/s on the base, 166666.7 rows/s with the change, gain 48.4183. Every check passed
  (inputs, batch_digests, cold_launches, whole_launch).

## How to reproduce

```bash
HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

No GPU: the row runs on 16 CPUs. Measured on an AMD EPYC 9R14 (AWS c7a.8xlarge); about 1 minute from an empty
cache, download included.

## What it builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), the Rust BPE encoder Halo already ships as its optional
`halo[gigatoken]` extra, is the fallback encoder for tokenizers the C encoder does not cover. The streaming reader,
page-window decode, C encoder, direct tokenizer load with its deferred check, packer and artifact reuse are this work.

## Limits

Streaming applies to packed raw text from a single local Parquet file with no test split.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @James-Begin, 2026-12-01
