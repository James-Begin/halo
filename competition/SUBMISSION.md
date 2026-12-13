# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category: data-processing
- Reference row: nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: lovable
- Writeup: https://halo-optimization-atlas.lovable.app/opt-nemotron
- Team lead: @James-Begin
- Branch of the public fork that holds the final code: opt-nemotron-next

## What changed and why

A packed raw-text bake of a local Parquet string column now streams directly from Parquet to Arrow without a `datasets`
map, in `halo/data/preprocessed/parquet_text.py`. Independent groups of Parquet pages, or runs of row groups, decode in
parallel via `halo/data/sources/parquet_pages.py`.

Each kit model's `tokenizer.json`, including this track's Tekken byte-level BPE, loads into Halo's C byte-level BPE encoder
in `halo/model_loading/byte_level_bpe.py` and `csrc/byte_level_bpe.c`. `LaunchLibrary` compiles the C source at import
in a background child after generating `unicode_classes.h` from the installed `tokenizers` package. A second child
process checks token IDs against Hugging Face Tokenizers on a trimmed merge table before publish in
`halo/model_loading/tokenizer_file.py`.

A C best-fit-decreasing packer in `halo/data/pipeline/document_packing.py` and `csrc/document_packing.c` writes packed
Arrow batches in source order directly as the final artifact. Standalone raw-text `tokenize_dataset` and plain local
Parquet `load_input_dataset` reuse the same C encoder and parallel page reader. `HALO_RAW_TEXT_GIGATOKEN=1` enables
this path.

## Result

Rows per second over the pinned FineWeb-Edu sample with 4,096-token BFD packing on 16 pinned CPUs, CPU only, 3
interleaved cold repeats per side after one discarded warm-up, deterministic with no seed, against base `71fadc48`:

- AMD EPYC 9R14 on AWS `c7a.8xlarge`: 3464.4 rows/s on base, 227272.7 rows/s with the change, gain 65.6023. Every kit
  check passed: `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.
- Intel Xeon Platinum 8488C on AWS `c7i.8xlarge`, 1-repeat: 3693.4 rows/s on base, 202839.8 rows/s with the change,
  54.92x gain, exact batch digest match.
- Companion tokenization row `nemotron-3.5-lightning-tokenization-cpu16`: 4198188.2 to 64047271.1 tok/s, gain 15.2559 across 3 repeats on AMD `c7a.8xlarge`;
  4350663.7 to 49147258.3 tok/s, 11.30x gain, 1-repeat on Intel `c7i.8xlarge`.
- Across all 8 kit models on this codebase: 50.36x to 67.68x on `data-processing-cpu16` and 8.48x to 15.54x on
  `tokenization-cpu16` on AMD `c7a`, and 44.27x to 56.44x and 7.54x to 12.14x on Intel `c7i`. Audits found 0 token-ID
  mismatches across all 1,112,064 non-surrogate Unicode code points and 108/108 hidden edge-case checks matching base
  `71fadc48`.

## How to reproduce

```bash
HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Runs on 16 CPUs with no GPU; about 1 minute from an empty cache, download included.

## Platforms used

- AWS EC2 `c7a.8xlarge` (16 pinned AMD EPYC 9R14 CPUs): ran the submitted 3-repeat `compare.py run` data-processing and tokenization benchmarks, the 8-model verification sweep, and the Unicode/edge-case parity audits.
- AWS EC2 `c7i.8xlarge` (16 pinned Intel Xeon Platinum 8488C CPUs): ran cross-architecture Intel verification benchmarks.
- Lovable: built and hosts the public interactive writeup, Nemotron 3.5 Lightning CPU data-pipeline schematic, and annotated diff viewer at https://halo-optimization-atlas.lovable.app/opt-nemotron (source: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), the optional `halo[gigatoken]` extra already shipped by Halo, is
the fallback encoder when Halo's C encoder does not cover a tokenizer or no C compiler is present. The streaming
Parquet reader, parallel page decoder, dynamic Unicode class generator, C BPE encoder, direct tokenizer load with
deferred check, C BFD packer, raw-text Arrow tokenizer, and artifact reuse are this work.

## Limits

Streaming packed bakes apply to packed raw text from a single local Parquet file with no test split. Batched C
tokenization applies to raw-text `tokenize_dataset` for covered byte-level and SentencePiece BPE tokenizers. All other
configurations fall back to Gigatoken or Hugging Face.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @James-Begin, 2026-12-01
