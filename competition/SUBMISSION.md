# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `data-processing`
- Reference row: `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: `lovable`
- Writeup: https://halo-optimization-atlas.lovable.app/opt-nemotron
- Team lead: `@James-Begin`
- Branch of the public fork that holds the final code: `opt-nemotron-next`

## What changed

- `halo/data/preprocessed/parquet_text.py` & `halo/data/sources/parquet_pages.py`: streams a local Parquet string column straight to packed Arrow shards without a `datasets.map` round-trip, decoding independent page windows or row-group runs in parallel.
- `halo/model_loading/byte_level_bpe.py`, `halo/model_loading/csrc/byte_level_bpe.c`, & `halo/model_loading/tokenizer_file.py`: loads `tokenizer.json` (Tekken byte-level BPE) into Halo's C BPE encoder. `LaunchLibrary` compiles the C source at import in a background child with `unicode_classes.h` generated from the installed `tokenizers` package; a second child verifies token IDs against Hugging Face Tokenizers before publish.
- `halo/data/pipeline/document_packing.py` & `halo/data/pipeline/csrc/document_packing.c`: 93-line C best-fit-decreasing packer writing packed Arrow batches in source order. Standalone raw-text `tokenize_dataset` and local Parquet `load_input_dataset` reuse the same C encoder and page reader (`HALO_RAW_TEXT_GIGATOKEN=1`).

## Result

Pinned FineWeb-Edu sample, 4,096-token BFD packing, 16 pinned CPUs, CPU only, 3 interleaved cold repeats + 1 warm-up per side, deterministic (no seed), base `71fadc48`:

- **AMD EPYC 9R14 (AWS `c7a.8xlarge`):** 3,464.4 -> 227,272.7 rows/s (65.6023x). Passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.
- **Intel Xeon Platinum 8488C (AWS `c7i.8xlarge`):** 3,693.4 -> 202,839.8 rows/s (54.92x, 1 repeat), exact digest match.
- **Tokenization (`nemotron-3.5-lightning-tokenization-cpu16`):** AMD `c7a` 4,198,188.2 -> 64,047,271.1 tok/s (15.2559x, 3 repeats); Intel `c7i` 4,350,663.7 -> 49,147,258.3 tok/s (11.30x, 1 repeat).
- **8-model parity:** 50.36x to 67.68x (`data-processing-cpu16`) and 8.48x to 15.54x (`tokenization-cpu16`) on AMD `c7a` (44.27x to 56.44x and 7.54x to 12.14x on Intel `c7i`); 0 token-ID mismatches across all 1,112,064 non-surrogate Unicode code points and 108/108 edge-case checks vs. base `71fadc48`.

## How to reproduce

```bash
HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

16 CPUs, no GPU; ~1 min from empty cache including download.

## Platforms used

- AWS EC2 `c7a.8xlarge` (16 pinned AMD EPYC 9R14 CPUs): submitted 3-repeat `compare.py run` data-processing and tokenization benchmarks, 8-model sweep, and Unicode/edge-case audits.
- AWS EC2 `c7i.8xlarge` (16 pinned Intel Xeon Platinum 8488C CPUs): Intel cross-architecture verification runs.
- Lovable: hosts the public writeup and source viewer at https://halo-optimization-atlas.lovable.app/opt-nemotron (repo: https://github.com/James-Begin/halo-systems-explorer).

## What it builds on

[Gigatoken](https://github.com/marcelroed/gigatoken) (`halo[gigatoken]`) is the fallback encoder when the C encoder does not cover a tokenizer or no C compiler is available. The streaming Parquet reader, parallel page decoder, dynamic Unicode table generator, C BPE encoder, deferred parity check, C BFD packer, and Arrow writer are new work.

## Limits

Streaming packed bakes cover packed raw text from one local Parquet file with no test split. Batched C tokenization covers raw-text `tokenize_dataset` for supported byte-level and SentencePiece BPE tokenizers. All other cases fall back to Gigatoken or Hugging Face.

## Acknowledgment

- Rules read and accepted by: `@James-Begin`, 2026-12-01
