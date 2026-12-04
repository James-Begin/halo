# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @James-Begin
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

A packed raw-text bake of a local Parquet string column now streams it instead of going through a `datasets` map
(`halo/data/preprocessed/parquet_text.py`). Independent groups of Parquet pages, or runs of row groups, decode in
parallel (`halo/data/sources/parquet_pages.py`). Gigatoken loads straight from `tokenizer.json` and encodes on its
native thread pool, while a child process builds the Hugging Face tokenizer to check the IDs before the bake is
published (`halo/model_loading/tokenizer_file.py`). A tokenizer class that only rebuilds the file's pipeline in its
constructor, as Gemma's and Qwen2's do, loads the same way once the pipeline it builds and the added tokens it keeps
match the file's (`halo/model_loading/tokenizer_file_reference.py`). A best-fit-decreasing packer in TRL's order
writes packed Arrow batches in source order (`halo/data/pipeline/document_packing.py`), and that file becomes the
artifact without a second write. Gemma's tokenizer runs on Gigatoken's SentencePiece backend, which encodes
concurrent serial calls without a lock, so each decode window splits into four serial calls of equal text bytes on a
thread per worker instead of one native parallel call. `HALO_RAW_TEXT_GIGATOKEN=1` selects Gigatoken for raw-text bakes. Packed rows and
token IDs are the same as the base's.

## Result

Rows per second over the whole pinned FineWeb-Edu sample, Gemma 4 26B A4B's tokenizer, 4,096-token BFD packing,
16 pinned CPUs on an AMD EPYC 9R14 (AWS c7a.8xlarge), CPU only, 3 interleaved cold repeats per side after a
discarded warm-up, no seed (deterministic):

- whole sample: 2970.6 rows/s on the base, 69979.0 rows/s with the change, gain 23.5570. Every check passed
  (inputs, batch_digests, cold_launches, whole_launch).

## How to reproduce

```bash
HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

No GPU: the row runs on 16 CPUs. Measured on an AMD EPYC 9R14 (AWS c7a.8xlarge); about 1 minute from an empty
cache, download included.

## What it builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), the Rust BPE encoder Halo already ships as its optional
`halo[gigatoken]` extra: its `from_json` loader and native batch encoder do the tokenization. The streaming
reader, page-window decode, direct tokenizer load with its deferred check, packer and artifact reuse are this work.

## Limits

Streaming applies to packed raw text from a single local Parquet file with no test split.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @James-Begin, 2026-12-01
