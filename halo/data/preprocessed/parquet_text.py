"""Bounded, ordered raw-text tokenization and packing directly from a local Parquet column."""

import functools
import glob
import os
import tempfile
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from queue import SimpleQueue
from threading import Event, Semaphore

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, Features, Value

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    ensure_cache_dir,
    pack_document_batch,
    resolve_map_num_proc,
)
from halo.data.pipeline.document_packing import pack_bfd_documents
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.model_loading.tokenizer_backend import (
    GigatokenDocumentTokenizer,
    GigatokenTokenizerProxy,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

# Additional threads contend with the serial Parquet decoder and Arrow writer on the same pipeline.
_MAX_STREAM_WORKERS = 8
# Decode and encode multiple packing units together to amortize the Rust/Arrow call overhead.
_PACK_UNITS_PER_READ = 2
_READ_BATCH_ROWS = _PACK_UNITS_PER_READ * PACK_BATCH_ROWS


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


def _read_parquet_batches(
    batches: Iterator[pa.RecordBatch],
    queue: SimpleQueue[pa.RecordBatch | BaseException | None],
    slots: Semaphore,
    done: Event,
) -> None:
    try:
        while True:
            slots.acquire()
            if done.is_set():
                return
            batch = next(batches, None)
            queue.put(batch)
            if batch is None:
                return
    except BaseException as exc:
        queue.put(exc)


def _prefetched_batches(
    queue: SimpleQueue[pa.RecordBatch | BaseException | None], slots: Semaphore
) -> Iterator[pa.RecordBatch]:
    while (batch := queue.get()) is not None:
        if isinstance(batch, BaseException):
            raise batch
        slots.release()
        yield batch

def _stream_workers(config: PreprocessingConfig) -> int:
    return max(1, min(resolve_map_num_proc(config.num_proc), _MAX_STREAM_WORKERS))


@contextmanager
def prefetch_parquet_text(
    source: ParquetTextSource, config: PreprocessingConfig
) -> Iterator[ParquetTextSource]:
    """Keep one bounded read window ahead, including during tokenizer setup."""
    with pq.ParquetFile(source.path, memory_map=True) as reader, ThreadPoolExecutor(max_workers=1) as pool:
        batches = reader.iter_batches(batch_size=_READ_BATCH_ROWS, columns=[config.text_field], use_threads=False)
        queue: SimpleQueue[pa.RecordBatch | BaseException | None] = SimpleQueue()
        slots = Semaphore(_stream_workers(config))
        done = Event()
        task = pool.submit(_read_parquet_batches, batches, queue, slots, done)
        try:
            yield ParquetTextSource(source.path, source.column_names, reader, _prefetched_batches(queue, slots))
        finally:
            done.set()
            slots.release()
            task.result()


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
) -> pa.ListArray:
    texts = batch.column(0)
    lengths = pc.binary_length(texts)
    if texts.null_count or pc.any(pc.equal(lengths, 0)).as_py():
        texts = pc.filter(texts, pc.greater(lengths, 0))
    return tokenizer.encode_document_ids(texts, cap, eos_id, parallel=False, keep_empty=keep_empty)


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
    if config.packing_strategy == "bfd":
        encode = functools.partial(_encode_batch, encoder, None, cap=config.max_length, keep_empty=eos_id is not None)
        pack = functools.partial(pack_bfd_documents, seq_length=config.max_length, eos_token_id=eos_id)
    else:
        encode = functools.partial(_encode_batch, encoder, eos_id, cap=None, keep_empty=False)
        pack = functools.partial(pack_document_batch, seq_length=config.max_length, strategy=config.packing_strategy)
    schema = pa.schema([(name, pa.list_(pa.int32())) for name in ("input_ids", "seq_lengths")])
    reader = nullcontext(source.reader) if source.reader is not None else pq.ParquetFile(source.path, memory_map=True)
    with reader as parquet:
        count = parquet.metadata.num_rows
        workers = max(1, min(_stream_workers(config), (count + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS))
        batches = source.batches
        if batches is None:
            batches = parquet.iter_batches(batch_size=_READ_BATCH_ROWS, columns=[config.text_field], use_threads=False)
        kept = 0

        def units(pool):
            nonlocal kept
            encoded = _ordered_batches(pool, encode, batches, max(1, workers // _PACK_UNITS_PER_READ))
            for unit in _pack_units(encoded):
                kept += len(unit)
                yield unit

        # A buffered Python file coalesces the IPC writer's small writes.
        with (
            tempfile.NamedTemporaryFile(dir=ensure_cache_dir(), suffix=".arrow", delete=False) as file,
            pa.ipc.new_stream(file, schema) as writer,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            for packed in _ordered_batches(pool, pack, units(pool), workers):
                writer.write_table(packed)
    if count and not kept:
        raise ValueError(
            f"Every example in the '{split}' split was dropped during tokenization ({count} → 0). "
            f"Check text_field={config.text_field!r}."
        )
    if not kept:
        raise ValueError(f"Cannot pack the {split} split: it has no rows.")
    report_rejected_rows(count, kept, f"tokenization of '{split}'")
    return Dataset.from_file(file.name)
