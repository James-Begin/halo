"""Streamed raw-text artifacts must train the same rows as eager preparation."""

import errno
import os
import stat
import threading

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk

from halo.data.preprocessed import parquet_text, prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.parquet_text import find_parquet_text_source
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import parquet_pages
from halo.data.sources.parquet_pages import row_group_windows
from halo.model_loading import byte_level_bpe as bpe
from halo.model_loading.tokenizer_file import GigatokenDocumentTokenizer
from tests.common.models import MISTRAL3_119B_MOE, PINNED_REVISIONS, QWEN3_0_6B
from tests.common.tokenizers import load_cached_config, load_cached_tokenizer

# The Mistral release's tokenizer revision, pinned here because tests/common belongs to the benchmark kit, which
# stays identical to the base commit.
_REVISIONS = {**PINNED_REVISIONS, MISTRAL3_119B_MOE: "a11f36bebf709121056b1dbcc943d1c6afbe494d"}


@pytest.fixture
def model_dir(tmp_path, request):
    pytest.importorskip("gigatoken")
    model = getattr(request, "param", QWEN3_0_6B)
    revision = _REVISIONS.get(model)
    directory = tmp_path / "model"
    load_cached_tokenizer(model, revision=revision).save_pretrained(directory)
    load_cached_config(model, revision=revision).save_pretrained(directory)
    return str(directory)


@pytest.mark.parametrize(
    ("model_dir", "strategy", "workers", "eos"),
    [
        pytest.param(QWEN3_0_6B, "bfd", 3, True, id="qwen-bfd"),
        pytest.param(QWEN3_0_6B, "bfd_split", 2, False, id="qwen-bfd-split"),
        pytest.param(QWEN3_0_6B, "wrapped", 1, True, id="qwen-wrapped"),
        pytest.param(MISTRAL3_119B_MOE, "bfd", 3, True, id="mistral-bfd"),
    ],
    indirect=["model_dir"],
)
def test_streamed_rows_match_the_eager_artifact(tmp_path, monkeypatch, model_dir, strategy, workers, eos):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet_text, "available_cpu_count", lambda: workers)
    # A whole rejected input batch, then more than one surviving pack unit and a partial tail.
    texts = [None, ""] * 2050 + [" 東京🚀", "abc\x00def", None, "x" * 128, "<|im_end|> [INST]", " ", "\n"] * 211
    table = pa.table({"body": pa.array(texts, type=pa.large_string()), "labels": [17] * len(texts)})
    parquet = tmp_path / "corpus.parquet"
    # Several decode windows, of pages or of row groups; rejection must not reset the pack boundaries.
    monkeypatch.setattr(parquet_pages, "_DECODE_WINDOW_BYTES", 4 << 10)
    if workers > 1 and strategy == "bfd":
        pq.write_table(table, parquet, use_dictionary=False, data_page_size=1024, write_batch_size=64)
        with pq.ParquetFile(parquet) as reader:
            windows = parquet_pages.read_text_page_metadata(str(parquet), reader, "body", workers)
        assert windows is not None and windows.num_row_groups > 1
    else:
        pq.write_table(table, parquet, row_group_size=117)
        with pq.ParquetFile(parquet) as reader:
            assert 1 < len(parquet_pages.row_group_windows(reader.metadata, "body", workers)) < reader.num_row_groups
    results = []
    source = f"file://{parquet}"
    for name, backend in (("eager", "hf"), ("stream", "gigatoken")):
        monkeypatch.setenv("HALO_RAW_TEXT_GIGATOKEN", "1" if name == "stream" else "0")
        if name == "stream":
            monkeypatch.setattr(bpe, "_library", bpe._start_build())
        config = PreprocessingConfig(
            model_name_or_path=model_dir,
            mode="text",
            text_field="body",
            tokenizer_backend="hf",
            pack_sequences=True,
            packing_strategy=strategy,
            num_proc=workers,
            max_length=7,
            append_eos=eos,
        )
        assert (find_parquet_text_source(source, config, None) is not None) == (name == "stream")
        dest = str(tmp_path / name)
        run_dataset_preparation(PrepareDatasetArguments(input=source, output=dest), config)
        rows = load_from_disk(dest)["train"]
        meta = load_preprocessed_metadata(dest)
        assert meta.config["tokenizer_backend"] == backend
        results.append((rows.with_format("arrow")[:], rows.features, rows.split, meta.total_train_examples))
    assert results[0][0].num_rows > 0
    assert results[0] == results[1]


@pytest.mark.parametrize("publish", ["link", "cross-device", "different-attributes"])
def test_streamed_arrow_publication(tmp_path, monkeypatch, model_dir, publish):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "corpus.parquet"
    dest = tmp_path / "out"
    pq.write_table(pa.table({"text": ["one document", "the next document"]}), source)
    config = PreprocessingConfig(
        model_name_or_path=model_dir, mode="text", pack_sequences=True, tokenizer_backend="gigatoken"
    )

    packed_files = []
    hardlink = os.link

    def link(path, target, **kwargs):
        if os.fspath(path).endswith(".arrow"):
            packed_files.append(os.stat(path).st_ino)
            if publish == "cross-device":
                raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))
        hardlink(path, target, **kwargs)

    monkeypatch.setattr(os, "link", link)
    if publish == "different-attributes":
        monkeypatch.setattr(os, "listxattr", lambda path: ["user.output"] if str(path).endswith(".arrow") else [])
        monkeypatch.setattr(os, "getxattr", lambda path, name: b"artifact")
    run_dataset_preparation(PrepareDatasetArguments(input=str(source), output=str(dest)), config)

    [packed_inode] = packed_files
    [shard] = (dest / "train").glob("*.arrow")
    assert (shard.stat().st_ino == packed_inode) == (publish == "link")
    ordinary_file = tmp_path / "ordinary.arrow"
    ordinary_file.touch()
    assert stat.S_IMODE(shard.stat().st_mode) == stat.S_IMODE(ordinary_file.stat().st_mode)
    rows = load_from_disk(dest)["train"]
    assert len(rows) == 1
    assert len(rows[0]["seq_lengths"]) == 2
    assert sum(rows[0]["seq_lengths"]) == len(rows[0]["input_ids"])


@pytest.mark.parametrize(("values", "message"), [([None, ""], "Every example"), ([], "has no rows")])
def test_empty_stream_does_not_publish(tmp_path, monkeypatch, model_dir, values, message):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array(values, type=pa.string())}), path)
    dest = tmp_path / "out"
    config = PreprocessingConfig(
        model_name_or_path=model_dir, mode="text", pack_sequences=True, tokenizer_backend="gigatoken"
    )
    with pytest.raises(ValueError, match=message):
        run_dataset_preparation(PrepareDatasetArguments(input=str(path), output=str(dest)), config)
    assert not dest.exists()


def test_stream_selection_preserves_validation_and_split_semantics(tmp_path, monkeypatch, model_dir):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "input.parquet"
    config = PreprocessingConfig(
        model_name_or_path=model_dir, mode="text", pack_sequences=True, tokenizer_backend="gigatoken"
    )
    pq.write_table(pa.table({"text": ["hello"], "image": ["img.png"]}), path)
    assert find_parquet_text_source(str(path), config, 0.25) is None
    with pytest.raises(ValueError, match="image column"):
        run_dataset_preparation(PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out")), config)
    pq.write_table(pa.table({"text": [b"not a text feature"]}), path)
    assert find_parquet_text_source(str(path), config, None) is None


def test_prefetch_stops_when_tokenizer_load_fails(tmp_path, monkeypatch, model_dir):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"text": ["example"] * 17000}), path)

    def unreadable(_config):
        raise OSError("tokenizer could not be loaded")

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", unreadable)
    dest = tmp_path / "out"
    config = PreprocessingConfig(
        model_name_or_path=model_dir,
        mode="text",
        pack_sequences=True,
        tokenizer_backend="gigatoken",
        trust_remote_code=True,
        num_proc=1,
    )
    with pytest.raises(OSError, match="tokenizer could not be loaded"):
        run_dataset_preparation(PrepareDatasetArguments(input=str(path), output=str(dest)), config)
    assert not dest.exists()


def test_decoders_read_through_their_own_parquet_file(tmp_path, monkeypatch):
    monkeypatch.setattr(parquet_pages, "_DECODE_WINDOW_BYTES", 4 << 10)
    monkeypatch.setattr(parquet_text, "available_cpu_count", lambda: 4)
    path = tmp_path / "corpus.parquet"
    texts = [f"document {index} " * 9 for index in range(4000)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=300, use_dictionary=False, data_page_size=1024)
    readers = {}
    read = pq.ParquetFile.read_row_groups

    def record(self, *args, **kwargs):
        readers.setdefault(id(self), set()).add(threading.get_ident())
        return read(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", record)
    config = PreprocessingConfig(model_name_or_path="unused", mode="text", pack_sequences=True, num_proc=4)
    source = parquet_text.ParquetTextSource(str(path), ["text"])
    with parquet_text.prefetch_parquet_text(source, config) as prefetched:
        rows = [text for batch in prefetched.batches for text in batch.column(0).to_pylist()]
    assert rows == texts
    # Page windows of every row group, decoded by several threads that never share a reader.
    assert len({thread for threads in readers.values() for thread in threads}) > 1
    assert all(len(threads) == 1 for threads in readers.values())


def test_decoded_windows_come_from_arrow_jemalloc_pool_until_the_prefetch_ends(tmp_path):
    if "jemalloc" not in pa.supported_memory_backends():
        pytest.skip("this Arrow build has no jemalloc pool")
    path = tmp_path / "corpus.parquet"
    texts = [f"document {index} " * 9 for index in range(4000)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=300, use_dictionary=False, data_page_size=1024)
    config = PreprocessingConfig(model_name_or_path="unused", mode="text", pack_sequences=True, num_proc=4)
    default = pa.default_memory_pool()
    jemalloc = pa.jemalloc_memory_pool()
    held = jemalloc.bytes_allocated()
    with parquet_text.prefetch_parquet_text(parquet_text.ParquetTextSource(str(path), ["text"]), config) as prefetched:
        assert pa.default_memory_pool().backend_name == "jemalloc"
        batches = list(prefetched.batches)
        assert jemalloc.bytes_allocated() - held >= sum(batch.nbytes for batch in batches) // 2
    assert pa.default_memory_pool().backend_name == default.backend_name
    assert [text for batch in batches for text in batch.column(0).to_pylist()] == texts


def test_a_file_below_one_window_per_worker_still_splits_across_the_workers(tmp_path):
    path = tmp_path / "corpus.parquet"
    texts = [f"document {index} " * 9 for index in range(4000)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=100, use_dictionary=False, data_page_size=1024)
    with pq.ParquetFile(path) as reader:
        # Far below one 32 MB window, yet split about evenly: every window holds at most a worker's share of the bytes.
        assert 6 <= len(row_group_windows(reader.metadata, "text", 6)) <= 7
        pages = parquet_pages.read_text_page_metadata(str(path), reader, "text", 6)
        assert pages is not None and pages.num_row_groups >= 6
        assert 6 <= len(row_group_windows(pages, "text", 6)) <= 7


def test_a_row_group_past_the_decode_window_streams_in_bounded_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(parquet_pages, "_MAX_UNCOMPRESSED_WINDOW", 64 << 10)
    monkeypatch.setattr(parquet_text, "available_cpu_count", lambda: 4)
    path = tmp_path / "corpus.parquet"
    texts = [f"document {index} " * 9 for index in range(40000)]
    # Version 2 data pages keep the stock reader; the second row group alone decodes past a window.
    pq.write_table(pa.table({"text": texts}), path, row_group_size=20000, data_page_version="2.0")
    with pq.ParquetFile(path) as reader:
        assert parquet_pages.read_text_page_metadata(str(path), reader, "text", 4) is None
        assert row_group_windows(reader.metadata, "text", 4) is None
    config = PreprocessingConfig(model_name_or_path="unused", mode="text", pack_sequences=True, num_proc=4)
    source = parquet_text.ParquetTextSource(str(path), ["text"])
    with parquet_text.prefetch_parquet_text(source, config) as prefetched:
        batches = list(prefetched.batches)
    assert [text for batch in batches for text in batch.column(0).to_pylist()] == texts
    assert max(batch.num_rows for batch in batches) <= parquet_text._READ_BATCH_ROWS


@pytest.mark.parametrize(("available", "workers", "parallel"), [(16, 14, None), (16, 16, None), (16, 4, False)])
def test_encoding_uses_rayon_for_the_bake_budget(tmp_path, monkeypatch, available, workers, parallel):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet_text, "available_cpu_count", lambda: available)
    path = tmp_path / "corpus.parquet"
    pq.write_table(pa.table({"text": ["some text"] * 10}), path)
    calls = []

    def encode(_tokenizer, _eos, batch, *, parallel, **_kwargs):
        calls.append(parallel)
        return pa.array([[1, 2]] * len(batch), type=pa.list_(pa.int32()))

    monkeypatch.setattr(parquet_text, "_encode_batch", encode)
    tokenizer = GigatokenDocumentTokenizer(None, 0, 3)
    config = PreprocessingConfig(
        model_name_or_path="unused", mode="text", pack_sequences=True, packing_strategy="wrapped", num_proc=workers
    )
    parquet_text.pack_parquet_text(parquet_text.ParquetTextSource(str(path), ["text"]), tokenizer, config, "train")
    assert calls == [parallel]


@pytest.mark.parametrize(("pack_sequences", "append_eos"), [(True, True), (False, True), (False, False)])
def test_raw_text_tokenize_dataset_matches_hf(tmp_path, monkeypatch, model_dir, pack_sequences, append_eos):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_RAW_TEXT_GIGATOKEN", "1")
    monkeypatch.setattr(bpe, "_library", bpe._start_build())
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = [None, "", "Hello world! 🚀", "e\u0301 \u0eb8\u0eba", "x " * 40, "", "last doc"]
    dataset = Dataset.from_dict({"text": texts, "id": list(range(len(texts)))})
    for sample in (dataset, dataset.select([6, 2, 0, 3, 4])):
        results = {}
        for backend in ("hf", "gigatoken"):
            monkeypatch.setenv("HALO_RAW_TEXT_GIGATOKEN", "1" if backend == "gigatoken" else "0")
            cfg = PreprocessingConfig(
                model_name_or_path=model_dir,
                mode="text",
                pack_sequences=pack_sequences,
                append_eos=append_eos,
                max_length=7,
                tokenizer_backend=backend,
                num_proc=4,
            )
            results[backend] = tokenize_dataset(sample, tokenizer, cfg, "train")[:]
        assert results["gigatoken"] == results["hf"]


def test_find_local_parquet_dataset_matches_datasets_loader(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet_pages, "_DECODE_WINDOW_BYTES", 4 << 10)
    monkeypatch.setattr(parquet_text, "available_cpu_count", lambda: 4)
    path = tmp_path / "corpus.parquet"
    texts = [f"document {index} " * 9 for index in range(4000)]
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(texts))], "text": texts}),
        path,
        use_dictionary=False,
        data_page_size=1024,
    )
    loaded = parquet_text.find_local_parquet_dataset(str(path))
    assert loaded is not None
    assert loaded["train"].column_names == ["id", "text"]
    assert loaded["train"]["text"] == texts
    assert loaded["train"]["id"] == [str(i) for i in range(len(texts))]


def test_default_hf_backend_streams_and_matches_opted_out_hf(tmp_path, monkeypatch, model_dir):
    """Default ``tokenizer_backend='hf'`` with no env flags uses the verified C BPE + streaming Parquet path, keeps
    ``tokenizer_backend='hf'`` in metadata, and matches the opted-out HF path bit-for-bit."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    texts = ["Hello world! 🚀", None, "", " 東京e\u0301", "<|im_end|> test", "word " * 12] * 30
    parquet = tmp_path / "default_hf.parquet"
    pq.write_table(pa.table({"text": texts}), parquet)
    source = f"file://{parquet}"

    monkeypatch.delenv("HALO_RAW_TEXT_GIGATOKEN", raising=False)
    monkeypatch.setattr(bpe, "_library", bpe._start_build())
    cfg_default = PreprocessingConfig(
        model_name_or_path=model_dir, mode="text", pack_sequences=True, max_length=16, num_proc=2
    )
    assert cfg_default.tokenizer_backend == "hf"
    assert find_parquet_text_source(source, cfg_default, None) is not None
    dest_default = str(tmp_path / "default")
    run_dataset_preparation(PrepareDatasetArguments(input=source, output=dest_default), cfg_default)
    rows_default = load_from_disk(dest_default)["train"].with_format("arrow")[:]
    meta_default = load_preprocessed_metadata(dest_default)
    assert meta_default.config["tokenizer_backend"] == "hf"

    monkeypatch.setenv("HALO_RAW_TEXT_GIGATOKEN", "0")
    cfg_eager = PreprocessingConfig(
        model_name_or_path=model_dir, mode="text", pack_sequences=True, max_length=16, num_proc=2
    )
    assert find_parquet_text_source(source, cfg_eager, None) is None
    dest_eager = str(tmp_path / "eager")
    run_dataset_preparation(PrepareDatasetArguments(input=source, output=dest_eager), cfg_eager)
    rows_eager = load_from_disk(dest_eager)["train"].with_format("arrow")[:]
    assert rows_default == rows_eager


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
