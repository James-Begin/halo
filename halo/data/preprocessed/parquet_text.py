"""Bounded, ordered raw-text tokenization and packing directly from a local Parquet column, and the packed
stream's reuse as the saved artifact."""

import errno
import functools
import glob
import json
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
from itertools import islice, pairwise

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
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend
from halo.model_loading.tokenizer_file import GigatokenDocumentTokenizer
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

# Encode several packing units per native call, but keep the original packing boundaries after rejection.
_READ_BATCH_ROWS = 4 * PACK_BATCH_ROWS
_READ_AHEAD_BATCHES = 4
# Serial calls per decode window on a SentencePiece backend. On the 16-CPU reference row 4 beat 1, 2, 3, 8 and 16:
# fewer leave CPUs idle, and more run slower.
_SERIAL_SLICES = 4


@dataclass(frozen=True)
class ParquetTextSource:
    path: str
    column_names: list[str]
    reader: pq.ParquetFile | None = None
    batches: Iterator[pa.RecordBatch] | None = None


def find_parquet_text_source(
    path: str, config: PreprocessingConfig, test_size: float | None
) -> ParquetTextSource | None:
    """Only a packed, unsplit, local string column needs neither random access nor Hugging Face feature decoding."""
    if (
        not config.pack_sequences
        or config.mode != "text"
        or config.is_vlm
        or config.tokenizer_backend != "gigatoken"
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
def prefetch_parquet_text(source: ParquetTextSource, config: PreprocessingConfig) -> Iterator[ParquetTextSource]:
    """Decode source-ordered windows ahead of tokenizer setup and encoding: independent page groups where the layout
    permits, else runs of the file's own row groups. A file that fits one window, or a row group that alone decodes
    past one, is read in bounded batches."""
    workers = min(available_cpu_count(), max(1, resolve_map_num_proc(config.num_proc)))
    with pq.ParquetFile(source.path, memory_map=True) as reader:
        # Decoders use the CPUs that the single-threaded tokenizer build leaves idle; at most 16 windows are read
        # ahead.
        decode_workers = min(workers, 16)
        metadata = read_text_page_metadata(source.path, reader, config.text_field, decode_workers) or reader.metadata
        windows = row_group_windows(metadata, config.text_field, decode_workers)
        if windows is None or len(windows) < 2:
            yield ParquetTextSource(source.path, source.column_names, reader, _parquet_batches(reader, config))
            return
        local = threading.local()
        with ExitStack() as readers, ThreadPoolExecutor(max_workers=decode_workers) as decoders:

            def decode(indexes: list[int]) -> pa.RecordBatch:
                # Every read sets its ParquetFile's thread option, so a decoder never shares one.
                if not hasattr(local, "pages"):
                    local.pages = readers.enter_context(
                        pq.ParquetFile(source.path, metadata=metadata, memory_map=True)
                    )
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
    parallel: bool | None,
) -> pa.ListArray:
    texts = batch.column(0)
    lengths = pc.binary_length(texts)
    if texts.null_count or pc.any(pc.equal(lengths, 0)).as_py():
        texts = pc.filter(texts, pc.greater(lengths, 0))
    return tokenizer.encode_document_ids(texts, cap, eos_id, parallel=parallel, keep_empty=keep_empty)


def _slices(batches: Iterable[pa.RecordBatch], parts: int) -> Iterator[pa.RecordBatch]:
    # Slices hold equal text bytes, not equal rows, so a slice of long documents does not finish last.
    for batch in batches:
        if not batch.num_rows:
            continue
        ends = np.cumsum(pc.binary_length(batch.column(0)).fill_null(0).to_numpy())
        cuts = np.searchsorted(ends, ends[-1] * np.arange(1, parts) // parts, side="right").tolist()
        bounds = [0, *cuts, batch.num_rows]
        yield from (batch.slice(start, end - start) for start, end in pairwise(bounds) if end > start)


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
        encoder = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    eos_id = tokenizer.eos_token_id if config.append_eos else None
    available = available_cpu_count()
    workers = min(available, max(1, resolve_map_num_proc(config.num_proc)))
    # Threads serialize on one native tokenizer, so a budget of most of the host goes to Rayon's pool, which spans it;
    # never nest it inside several Python workers.
    native_parallel = workers > 1 and 2 * workers > available
    # Concurrent serial calls on Gigatoken's SentencePiece backend run without a lock and finish sooner than its own
    # parallel batch, so each window is split into a few serial calls that run on a thread per worker instead.
    split = native_parallel and type(getattr(getattr(encoder, "native", None), "backend", None)).__name__ == (
        "SentencePieceTokenizer"
    )
    encode_workers = workers if split else 1 if native_parallel else min(workers, _READ_AHEAD_BATCHES)
    parallel = None if native_parallel and not split else False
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
        if split:
            batches = _slices(batches, _SERIAL_SLICES)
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
