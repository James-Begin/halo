"""Bounded, ordered raw-text tokenization and packing directly from a local Parquet column, parallel local Parquet
reading, batched Arrow raw-text tokenization, and reuse of a streamed Arrow shard."""

import errno
import functools
import glob
import json
import logging
import os
import shutil
import stat
import tempfile
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from itertools import islice
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, Features, Value
from datasets.config import DATASET_STATE_JSON_FILENAME, MAX_SHARD_SIZE
from datasets.utils.py_utils import convert_file_size_to_int

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    ensure_cache_dir,
    pack_document_batch,
    resolve_map_num_proc,
)
from halo.data.pipeline.document_packing import pack_bfd_documents
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.parquet_pages import read_text_page_metadata, row_group_windows
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.env import env_flag
from halo.hardware import available_cpu_count
from halo.model_loading.byte_level_bpe import ByteLevelBPE
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend
from halo.model_loading.tokenizer_file import (
    GigatokenDocumentTokenizer,
    UnsupportedFileDocumentTokenizer,
    find_raw_document_encoder,
)
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

logger = logging.getLogger(__name__)

# Encode several packing units per native call, but keep the original packing boundaries after rejection.
_READ_BATCH_ROWS = 4 * PACK_BATCH_ROWS
_TOKENIZE_BATCH_ROWS = 16 * PACK_BATCH_ROWS
_READ_AHEAD_BATCHES = 4
# How long Arrow's jemalloc pool holds a freed page before it returns the page to the kernel.
_JEMALLOC_DECAY_MS = 10_000
# Ceiling on a single local Parquet file decoded in parallel into a cached Arrow file before streaming falls back.
_MAX_PARALLEL_PARQUET_BYTES = 1 << 30


@dataclass(frozen=True)
class ParquetTextSource:
    path: str
    column_names: list[str]
    reader: pq.ParquetFile | None = None
    batches: Iterator[pa.RecordBatch] | None = None


def _fast_raw_text_enabled(config: PreprocessingConfig) -> bool:
    """Use Halo's verified C BPE / streaming Parquet path for ``gigatoken``, and by default for ``hf`` unless opted
    out via ``HALO_RAW_TEXT_GIGATOKEN=0``."""
    return config.tokenizer_backend == "gigatoken" or (
        config.tokenizer_backend == "hf" and env_flag("HALO_RAW_TEXT_GIGATOKEN", default=True)
    )


def find_parquet_text_source(
    path: str, config: PreprocessingConfig, test_size: float | None
) -> ParquetTextSource | None:
    """Only a packed, unsplit, local string column needs neither random access nor Hugging Face feature decoding."""
    if (
        not config.pack_sequences
        or config.mode != "text"
        or config.is_vlm
        or not _fast_raw_text_enabled(config)
        or test_size
    ):
        return None
    kind, _, key = parse_dataset_source(path)
    if kind != "local" or data_file_builder(key) != "parquet" or glob.has_magic(key) or not os.path.isfile(key):
        return None
    schema = pq.read_schema(key)
    feature = Features.from_arrow_schema(schema).get(config.text_field)
    if not isinstance(feature, Value) or feature.dtype not in ("string", "large_string"):
        return None
    dtype = schema.field(config.text_field).type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        return None
    return ParquetTextSource(key, schema.names)


def _parquet_batches(reader: pq.ParquetFile, config: PreprocessingConfig) -> Iterator[pa.RecordBatch]:
    return reader.iter_batches(batch_size=_READ_BATCH_ROWS, columns=[config.text_field], use_threads=False)


@contextmanager
def _jemalloc_pool() -> Iterator[None]:
    # Windows, token lists and packed rows are allocated and freed on different threads all bake long. Arrow's
    # jemalloc pool reuses their pages while it holds them; the default mimalloc pool returns freed pages to the kernel
    # within milliseconds, and each one faults in again. The decay applies to arenas jemalloc creates from here on.
    if "jemalloc" not in pa.supported_memory_backends():
        yield
        return
    previous = pa.default_memory_pool()
    pa.jemalloc_set_decay_ms(_JEMALLOC_DECAY_MS)
    pa.set_memory_pool(pa.jemalloc_memory_pool())
    try:
        yield
    finally:
        pa.set_memory_pool(previous)


@contextmanager
def prefetch_parquet_text(source: ParquetTextSource, config: PreprocessingConfig) -> Iterator[ParquetTextSource]:
    """Decode source-ordered windows ahead of tokenizer setup and encoding: independent page groups where the layout
    permits, else runs of the file's own row groups. A file that fits one window, or a row group that alone decodes
    past one, is read in bounded batches."""
    workers = min(available_cpu_count(), max(1, resolve_map_num_proc(config.num_proc)))
    with _jemalloc_pool(), pq.ParquetFile(source.path, memory_map=True) as reader:
        # Decoders use the CPUs that the single-threaded tokenizer build leaves idle; at most 16 windows are read
        # ahead.
        decode_workers = min(workers, 16)
        metadata = read_text_page_metadata(source.path, reader, config.text_field, decode_workers) or reader.metadata
        windows = row_group_windows(metadata, config.text_field, decode_workers)
        if windows is None or len(windows) < 2:
            yield ParquetTextSource(source.path, source.column_names, reader, _parquet_batches(reader, config))
            return
        local = threading.local()
        readers_lock = threading.Lock()
        with ExitStack() as readers, ThreadPoolExecutor(max_workers=decode_workers) as decoders:

            def decode(indexes: list[int]) -> pa.RecordBatch:
                # Every read sets its ParquetFile's thread option, so a decoder never shares one.
                if not hasattr(local, "pages"):
                    pf = pq.ParquetFile(source.path, metadata=metadata, memory_map=True)
                    with readers_lock:
                        local.pages = readers.enter_context(pf)
                chunks = local.pages.read_row_groups(indexes, columns=[config.text_field], use_threads=False).column(0)
                texts = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
                return pa.record_batch([texts], names=[config.text_field])

            groups = iter(windows)
            pending = deque(decoders.submit(decode, group) for group in islice(groups, decode_workers))

            def decoded() -> Iterator[pa.RecordBatch]:
                for group in groups:
                    batch = pending.popleft().result()
                    pending.append(decoders.submit(decode, group))
                    yield batch
                while pending:
                    yield pending.popleft().result()

            yield ParquetTextSource(source.path, source.column_names, reader, decoded())


def find_local_parquet_dataset(path: str) -> DatasetDict | None:
    """Read a plain local Parquet file in parallel into a memory-mapped Arrow cache file, or ``None`` when the file
    carries Hugging Face feature metadata, nested columns, or exceeds the parallel-decode size budget."""
    kind, _, key = parse_dataset_source(path)
    if kind != "local" or data_file_builder(key) != "parquet" or glob.has_magic(key) or not os.path.isfile(key):
        return None
    workers = min(available_cpu_count(), 16)
    if workers < 2:
        return None
    with _jemalloc_pool(), pq.ParquetFile(key, memory_map=True) as reader:
        schema = reader.schema_arrow
        if (
            b"huggingface" in (schema.metadata or {})
            or any(pa.types.is_nested(field.type) for field in schema)
            or reader.metadata.num_rows == 0
        ):
            return None
        uncompressed = sum(reader.metadata.row_group(i).total_byte_size for i in range(reader.metadata.num_row_groups))
        if uncompressed > _MAX_PARALLEL_PARQUET_BYTES:
            return None
        column_plans: list[tuple[str, pa.DataType, pq.FileMetaData | None, list[list[int]] | None]] = []
        has_parallel_pages = False
        for field in schema:
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                meta = read_text_page_metadata(key, reader, field.name, workers)
                windows = row_group_windows(meta, field.name, workers) if meta is not None else None
                if windows is not None and len(windows) >= 2:
                    has_parallel_pages = True
                    column_plans.append((field.name, field.type, meta, windows))
                    continue
            column_plans.append((field.name, field.type, None, None))
        if not has_parallel_pages and reader.metadata.num_row_groups < 2:
            return None

        with ExitStack() as readers, ThreadPoolExecutor(max_workers=workers) as pool:
            local = threading.local()
            readers_lock = threading.Lock()

            def read_window(meta: pq.FileMetaData, name: str, indexes: list[int]) -> pa.Array:
                cache = getattr(local, "files", None)
                if cache is None:
                    cache = local.files = {}
                pf = cache.get(id(meta))
                if pf is None:
                    opened = pq.ParquetFile(key, metadata=meta, memory_map=True)
                    with readers_lock:
                        pf = cache[id(meta)] = readers.enter_context(opened)
                col = pf.read_row_groups(indexes, columns=[name], use_threads=False).column(0)
                return col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()

            def read_whole(name: str) -> pa.ChunkedArray:
                with pq.ParquetFile(key, memory_map=True) as pf:
                    return pf.read(columns=[name], use_threads=False).column(0)

            futures = []
            for name, dtype, meta, windows in column_plans:
                if meta is not None and windows is not None:
                    futures.append((name, dtype, [pool.submit(read_window, meta, name, w) for w in windows]))
                else:
                    futures.append((name, dtype, pool.submit(read_whole, name)))

            arrays = []
            for _name, dtype, item in futures:
                col = pa.chunked_array([f.result() for f in item]) if isinstance(item, list) else item.result()
                if col.type != dtype:
                    col = col.cast(dtype)
                arrays.append(col)

        table = pa.table(arrays, schema=schema)
        path_out: str | None = None
        try:
            with (
                tempfile.NamedTemporaryFile(dir=ensure_cache_dir(), suffix=".arrow", delete=False) as file,
                pa.ipc.new_stream(file, schema) as writer,
            ):
                path_out = file.name
                writer.write_table(table)
            return DatasetDict({"train": Dataset.from_file(path_out, split="train")})
        except BaseException:
            if path_out is not None and os.path.exists(path_out):
                os.unlink(path_out)
            raise


def _ordered_batches(pool: ThreadPoolExecutor, fn, batches: Iterable, limit: int) -> Iterator:
    pending = deque()
    for batch in batches:
        pending.append(pool.submit(fn, batch))
        if len(pending) >= limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _encode_batch(
    tokenizer: GigatokenDocumentTokenizer | GigatokenTokenizerProxy,
    eos_id: int | None,
    batch: pa.RecordBatch,
    *,
    cap: int | None,
    keep_empty: bool,
    parallel: bool | int | None,
) -> pa.ListArray:
    texts = batch.column(0)
    lengths = pc.binary_length(texts)
    if texts.null_count or pc.any(pc.equal(lengths, 0)).as_py():
        texts = pc.filter(texts, pc.greater(lengths, 0))
    return tokenizer.encode_document_ids(texts, cap, eos_id, parallel=parallel, keep_empty=keep_empty)


def tokenize_text_dataset(
    dataset: Dataset, tokenizer: Any, config: PreprocessingConfig, split_name: str
) -> Dataset | None:
    """Tokenize a raw-text Arrow dataset in batches through Halo's C byte-level BPE, or ``None`` when the C encoder
    does not cover the config or tokenizer."""
    if (
        config.mode != "text"
        or not _fast_raw_text_enabled(config)
        or config.train_on_completions_only
        or config.text_field not in dataset.column_names
    ):
        return None
    feature = dataset.features.get(config.text_field)
    if not isinstance(feature, Value) or feature.dtype not in ("string", "large_string"):
        return None
    dtype = dataset.data.schema.field(config.text_field).type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        return None
    encoder = find_raw_document_encoder(tokenizer)
    if encoder is None:
        return None

    eos_id = encoder.eos_token_id if config.append_eos else None
    truncated = config.max_length - 1 if eos_id is not None else config.max_length
    cap = None if config.pack_sequences else truncated
    workers = min(available_cpu_count(), max(1, resolve_map_num_proc(config.num_proc)))
    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])
    count = len(dataset)
    kept = 0
    logger.info(f"Tokenizing {split_name} split ({count} examples)...")
    path_out: str | None = None
    try:
        with (
            _jemalloc_pool(),
            tempfile.NamedTemporaryFile(dir=ensure_cache_dir(), suffix=".arrow", delete=False) as file,
            pa.ipc.new_stream(file, schema) as writer,
        ):
            path_out = file.name
            arrow_ds = dataset.select_columns([config.text_field]).with_format("arrow")
            for table in arrow_ds.iter(batch_size=_TOKENIZE_BATCH_ROWS):
                for batch in table.to_batches():
                    ids = _encode_batch(encoder, eos_id, batch, cap=cap, keep_empty=False, parallel=workers)
                    if not len(ids):
                        continue
                    kept += len(ids)
                    ones = pa.array(np.ones(len(ids.values), dtype=np.int8))
                    mask = pa.ListArray.from_arrays(ids.offsets, ones)
                    writer.write_batch(pa.record_batch([ids, mask], schema=schema))
        if count > 0 and kept == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({count} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
                f"or an assistant_message_template that does not match the rendered assistant turn, "
                f"not max_length={config.max_length}. Inspect one raw example against the config."
            )
        report_rejected_rows(count, kept, f"tokenization of '{split_name}' (rows over max_length={config.max_length})")
        return Dataset.from_file(path_out)
    except BaseException:
        if path_out is not None and os.path.exists(path_out):
            os.unlink(path_out)
        raise


def _pack_units(encoded: Iterable[pa.ListArray]) -> Iterator[pa.Table]:
    # A rejection shifts all following pack boundaries, even across a Parquet row group.
    pending = []
    held = 0
    for ids in encoded:
        while len(ids):
            take = min(PACK_BATCH_ROWS - held, len(ids))
            pending.append(ids.slice(0, take))
            ids = ids.slice(take)
            held += take
            if held == PACK_BATCH_ROWS:
                yield pa.table({"input_ids": pa.chunked_array(pending)})
                pending, held = [], 0
    if held:
        yield pa.table({"input_ids": pa.chunked_array(pending)})


def pack_parquet_text(source: ParquetTextSource, tokenizer, config: PreprocessingConfig, split: str) -> Dataset:
    """Stream into a scratch Arrow file while bounding queued encode and pack batches."""
    if isinstance(tokenizer, GigatokenDocumentTokenizer):
        encoder = tokenizer
    else:
        reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
        if config.tokenizer_backend == "hf":
            encoder = find_raw_document_encoder(tokenizer)
            if encoder is None:
                raise UnsupportedFileDocumentTokenizer(config.model_name_or_path)
        else:
            encoder = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    eos_id = tokenizer.eos_token_id if config.append_eos else None
    available = available_cpu_count()
    workers = min(available, max(1, resolve_map_num_proc(config.num_proc)))
    c_bpe = isinstance(getattr(encoder, "native", None), ByteLevelBPE)
    # Threads serialize on one native tokenizer, so Halo's C BPE scales directly to `workers`, while Gigatoken's Rayon
    # pool spans the host only when the bake holds most of it.
    native_parallel = c_bpe or (workers > 1 and 2 * workers > available)
    encode_workers = 1 if native_parallel else min(workers, _READ_AHEAD_BATCHES)
    parallel: bool | int | None = workers if c_bpe else (None if native_parallel else False)
    if config.packing_strategy == "bfd":
        encode = functools.partial(
            _encode_batch,
            encoder,
            None,
            cap=None if native_parallel else config.max_length,
            keep_empty=eos_id is not None,
            parallel=parallel,
        )
        pack = functools.partial(pack_bfd_documents, seq_length=config.max_length, eos_token_id=eos_id)
    else:
        encode = functools.partial(_encode_batch, encoder, eos_id, cap=None, keep_empty=False, parallel=parallel)
        pack = functools.partial(pack_document_batch, seq_length=config.max_length, strategy=config.packing_strategy)
    schema = pa.schema([(name, pa.list_(pa.int32())) for name in ("input_ids", "seq_lengths")])
    reader = nullcontext(source.reader) if source.reader is not None else pq.ParquetFile(source.path, memory_map=True)
    with reader as parquet:
        count = parquet.metadata.num_rows
        batches = source.batches
        if batches is None:
            batches = _parquet_batches(parquet, config)
        kept = 0

        # A buffered Python file coalesces the IPC writer's small writes.
        with (
            tempfile.NamedTemporaryFile(dir=ensure_cache_dir(), suffix=".arrow", delete=False) as file,
            pa.ipc.new_stream(file, schema) as writer,
            ThreadPoolExecutor(max_workers=encode_workers) as pool,
        ):
            write_packed = writer.write_batch if config.packing_strategy == "bfd" else writer.write_table
            encoded = _ordered_batches(pool, encode, batches, encode_workers + 1)
            for unit in _pack_units(encoded):
                kept += unit.num_rows
                write_packed(pack(unit))
    if count and not kept:
        raise ValueError(
            f"Every example in the '{split}' split was dropped during tokenization ({count} → 0). "
            f"Check text_field={config.text_field!r}."
        )
    if not kept:
        raise ValueError(f"Cannot pack the {split} split: it has no rows.")
    report_rejected_rows(count, kept, f"tokenization of '{split}'")
    return Dataset.from_file(file.name)


def _promote_arrow_shard(source: str, target: str) -> None:
    """Keep the publisher's ownership and access attributes when reusing a scratch shard."""
    source_info, target_info = os.stat(source), os.stat(target)
    same_owner = (source_info.st_uid, source_info.st_gid) == (target_info.st_uid, target_info.st_gid)
    try:
        same_attributes = (
            same_owner
            and hasattr(os, "listxattr")
            and {name: os.getxattr(source, name) for name in os.listxattr(source)}
            == {name: os.getxattr(target, name) for name in os.listxattr(target)}
        )
    except OSError:
        same_attributes = False
    if same_attributes:
        os.chmod(source, stat.S_IMODE(target_info.st_mode))
        # This placeholder lives in the unpublished staging tree. Installing into an empty slot avoids the
        # synchronous data writeback some filesystems trigger when rename replaces an existing file.
        os.unlink(target)
        os.replace(source, target)
    else:
        shutil.copyfile(source, target)


def save_streamed_artifact(splits: dict[str, Dataset], output_dir: str, streamed_splits: tuple[str, ...]) -> None:
    """Save ``splits`` unsharded, reusing each streamed split's complete Arrow file as its shard when it fits one
    shard on the output filesystem."""
    max_shard_bytes = convert_file_size_to_int(MAX_SHARD_SIZE)
    with tempfile.TemporaryDirectory(dir=output_dir) as temp_dir:
        linked_shards = {}
        for split in streamed_splits:
            cache_files = splits[split].cache_files
            if len(cache_files) != 1:
                continue
            source = cache_files[0]["filename"]
            if os.path.getsize(source) >= max_shard_bytes:
                continue
            link = os.path.join(temp_dir, split)
            try:
                os.link(source, link)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                    raise
                continue
            linked_shards[split] = link

        # Datasets owns the sidecar format. Keep the full data's fingerprint in the empty view.
        views = DatasetDict(
            {
                split: data.select([], new_fingerprint=data._fingerprint) if split in linked_shards else data
                for split, data in splits.items()
            }
        )
        views.save_to_disk(output_dir, num_shards=dict.fromkeys(linked_shards, 1))
        for split, link in linked_shards.items():
            split_dir = os.path.join(output_dir, split)
            with open(os.path.join(split_dir, DATASET_STATE_JSON_FILENAME), encoding="utf-8") as handle:
                [shard] = json.load(handle)["_data_files"]
            _promote_arrow_shard(link, os.path.join(split_dir, shard["filename"]))
