"""Best-fit decreasing packing for a raw Arrow token column: ``csrc/document_packing.c`` under
``HALO_RAW_TEXT_GIGATOKEN`` where a C compiler exists, the same layout in Python otherwise."""

import ctypes
from bisect import bisect_left, insort
from collections import deque
from itertools import chain
from pathlib import Path

import numpy as np
import pyarrow as pa

from halo.env import env_flag
from halo.kernels.launch_library import LaunchLibrary

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_POINTER = ctypes.c_void_p
_SIGNATURES = {
    "bfd_pack": (
        ctypes.c_int64,
        [*[_POINTER] * 4, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, *[_POINTER] * 5],
    )
}

# Compiled for the raw-text bakes that stream through it.
_library = (
    LaunchLibrary(Path(__file__).with_name("csrc") / "document_packing.c", _SIGNATURES)
    if env_flag("HALO_RAW_TEXT_GIGATOKEN", default=True)
    else None
)


def _bfd_layout(lengths: np.ndarray, seq_length: int) -> tuple[list[list[int]], list[int]]:
    available_spaces: list[int] = []
    open_rows: dict[int, deque[int]] = {}
    rows: list[list[int]] = []
    row_lengths: list[int] = []
    document_lengths = lengths.tolist()

    # TRL preserves source order for ties and takes the oldest row at each remaining capacity.
    for document in np.argsort(-lengths, kind="stable").tolist():
        length = document_lengths[document]
        if length == 0:
            break
        candidate = bisect_left(available_spaces, length)
        if candidate == len(available_spaces):
            space = seq_length
            row = len(rows)
            rows.append([])
            row_lengths.append(0)
        else:
            space = available_spaces[candidate]
            matching_rows = open_rows[space]
            row = matching_rows.popleft()
            if not matching_rows:
                del open_rows[space]
                available_spaces.pop(candidate)

        rows[row].append(document)
        row_lengths[row] += length
        remaining = space - length
        if remaining:
            matching_rows = open_rows.get(remaining)
            if matching_rows is None:
                insort(available_spaces, remaining)
                open_rows[remaining] = deque([row])
            else:
                matching_rows.append(row)

    return rows, row_lengths


def _gather_with_eos(
    values: pa.Array, offsets: np.ndarray, sizes: np.ndarray, raw_sizes: np.ndarray, eos_token_id: int
) -> pa.Array:
    """Gather each clipped span and fill its EOS slot in the packed buffer."""
    ends = np.cumsum(sizes, dtype=np.int64)
    packed = np.empty(int(ends[-1]) if len(ends) else 0, dtype=np.int32)
    source = memoryview(np.ascontiguousarray(values.to_numpy(zero_copy_only=False), dtype=np.int32))
    target_view = memoryview(packed)
    for start, target, count in zip(offsets.tolist(), (ends - sizes).tolist(), raw_sizes.tolist(), strict=True):
        target_view[target : target + count] = source[start : start + count]
    packed[ends[raw_sizes < sizes] - 1] = eos_token_id
    return pa.array(packed)


def _pack_in_c(
    library: ctypes.CDLL,
    values: pa.Array,
    offsets: np.ndarray,
    sizes: np.ndarray,
    raw_sizes: np.ndarray,
    seq_length: int,
    eos_token_id: int | None,
) -> tuple[pa.Array, np.ndarray, np.ndarray, np.ndarray]:
    """``bfd_pack``: packed tokens, ordered sizes, and token and document offsets per row."""
    count = len(sizes)
    if count == 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        zero_off = np.zeros(1, dtype=np.int32)
        return pa.array(empty_i32), empty_i32, zero_off, zero_off
    sizes64 = np.ascontiguousarray(sizes, dtype=np.int64)
    raw64 = np.ascontiguousarray(raw_sizes, dtype=np.int64)
    offsets64 = np.ascontiguousarray(offsets[:-1], dtype=np.int64)
    source = np.ascontiguousarray(values.to_numpy(zero_copy_only=False), dtype=np.int32)
    total_tokens = int(sizes64.sum())
    if total_tokens > _INT32_MAX or count > _INT32_MAX:
        raise OverflowError(
            f"Best-fit decreasing packing batch ({total_tokens} tokens, {count} docs) exceeds int32 ListArray offsets."
        )
    order = np.empty(count, dtype=np.int64)
    row_docs = np.empty(count, dtype=np.int32)
    row_lens = np.empty(count, dtype=np.int32)
    packed = np.empty(total_tokens, dtype=np.int32)
    packed_count = np.zeros(1, dtype=np.int64)
    arrays = (sizes64, raw64, offsets64, source)
    rows = library.bfd_pack(
        *(array.ctypes.data for array in arrays),
        count,
        seq_length,
        -1 if eos_token_id is None else eos_token_id,
        *(array.ctypes.data for array in (order, row_docs, row_lens, packed, packed_count)),
    )
    if rows < 0:
        raise RuntimeError("bfd_pack failed (invalid document offsets/sizes or allocation failure).")
    ordered_sizes = sizes[order[: packed_count[0]]].astype(np.int32, copy=False)
    token_offsets = np.concatenate(([0], np.cumsum(row_lens[:rows], dtype=np.int64))).astype(np.int32)
    document_offsets = np.concatenate(([0], np.cumsum(row_docs[:rows], dtype=np.int64))).astype(np.int32)
    return pa.array(packed), ordered_sizes, token_offsets, document_offsets


def pack_bfd_documents(documents: pa.Table, seq_length: int, *, eos_token_id: int | None = None) -> pa.RecordBatch:
    """Pack a raw int32 token column in TRL BFD order, truncating overflow and preserving document lengths."""
    if seq_length < 1 or seq_length > _INT32_MAX:
        raise ValueError("Best-fit decreasing packing requires a positive sequence length within int32 range.")
    if eos_token_id is not None and not (_INT32_MIN <= eos_token_id <= _INT32_MAX):
        raise ValueError(f"eos_token_id {eos_token_id} does not fit in int32.")
    chunks = documents["input_ids"]
    column = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
    if column.null_count != 0 or column.values.null_count != 0:
        raise ValueError("Best-fit decreasing packing requires non-null input_ids lists and token values.")
    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
        raise TypeError(f"Best-fit decreasing packing requires a list column, not {column.type}.")
    offsets = np.asarray(column.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    if len(offsets) < 1 or int(offsets[0]) < 0 or int(offsets[-1]) > len(column.values):
        raise ValueError("Invalid Arrow list offsets for document packing.")
    diffs = np.diff(offsets)
    if len(diffs) and int(diffs.min()) < 0:
        raise ValueError("Non-monotonic Arrow list offsets for document packing.")
    raw_sizes = np.minimum(diffs, seq_length)
    sizes = raw_sizes + (raw_sizes < seq_length) if eos_token_id is not None else raw_sizes
    total_tokens = int(sizes.sum(dtype=np.int64))
    if total_tokens > _INT32_MAX or len(sizes) > _INT32_MAX:
        raise OverflowError(
            f"Best-fit decreasing packing batch ({total_tokens} tokens, {len(sizes)} docs) exceeds int32 ListArray offsets."
        )
    library = _library.load() if _library is not None else None
    if library is not None:
        packed, ordered_sizes, token_offsets, document_offsets = _pack_in_c(
            library, column.values, offsets, sizes, raw_sizes, seq_length, eos_token_id
        )
    else:
        rows, row_lengths = _bfd_layout(sizes, seq_length)
        order = np.fromiter(chain.from_iterable(rows), dtype=np.intp)
        ordered_sizes = sizes[order].astype(np.int32, copy=False)
        if eos_token_id is None:
            views = pa.ListViewArray.from_arrays(offsets[order], ordered_sizes, column.values)
            packed = views.flatten()
        else:
            packed = _gather_with_eos(column.values, offsets[order], ordered_sizes, raw_sizes[order], eos_token_id)
        token_offsets = np.cumsum([0, *row_lengths], dtype=np.int64).astype(np.int32)
        document_offsets = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int64).astype(np.int32)
    return pa.record_batch(
        [pa.ListArray.from_arrays(token_offsets, packed), pa.ListArray.from_arrays(document_offsets, ordered_sizes)],
        names=["input_ids", "seq_lengths"],
    )
