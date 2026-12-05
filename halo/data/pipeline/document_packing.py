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
    if env_flag("HALO_RAW_TEXT_GIGATOKEN")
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
    ends = np.cumsum(sizes, dtype=np.int32)
    packed = np.empty(int(ends[-1]) if len(ends) else 0, dtype=np.int32)
    source = memoryview(values.to_numpy())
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
    sizes64, raw64 = sizes.astype(np.int64), raw_sizes.astype(np.int64)
    offsets64 = np.ascontiguousarray(offsets[:-1], dtype=np.int64)
    source = np.ascontiguousarray(values.to_numpy(), dtype=np.int32)
    order = np.empty(count, dtype=np.int64)
    row_docs = np.empty(count, dtype=np.int32)
    row_lens = np.empty(count, dtype=np.int32)
    packed = np.empty(int(sizes64.sum()), dtype=np.int32)
    packed_count = np.zeros(1, dtype=np.int64)
    arrays = (sizes64, raw64, offsets64, source)
    rows = library.bfd_pack(
        *(array.ctypes.data for array in arrays),
        count,
        seq_length,
        -1 if eos_token_id is None else eos_token_id,
        *(array.ctypes.data for array in (order, row_docs, row_lens, packed, packed_count)),
    )
    ordered_sizes = sizes[order[: packed_count[0]]]
    token_offsets = np.concatenate(([0], np.cumsum(row_lens[:rows]))).astype(np.int32)
    document_offsets = np.concatenate(([0], np.cumsum(row_docs[:rows]))).astype(np.int32)
    return pa.array(packed), ordered_sizes, token_offsets, document_offsets


def pack_bfd_documents(documents: pa.Table, seq_length: int, *, eos_token_id: int | None = None) -> pa.RecordBatch:
    """Pack a raw int32 token column in TRL BFD order, truncating overflow and preserving document lengths."""
    if seq_length < 1:
        raise ValueError("Best-fit decreasing packing requires a positive sequence length.")
    chunks = documents["input_ids"]
    column = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
    offsets = column.offsets.to_numpy()
    raw_sizes = np.minimum(np.diff(offsets), seq_length)
    sizes = raw_sizes + (raw_sizes < seq_length) if eos_token_id is not None else raw_sizes
    library = _library.load() if _library is not None else None
    if library is not None:
        packed, ordered_sizes, token_offsets, document_offsets = _pack_in_c(
            library, column.values, offsets, sizes, raw_sizes, seq_length, eos_token_id
        )
    else:
        rows, row_lengths = _bfd_layout(sizes, seq_length)
        order = np.fromiter(chain.from_iterable(rows), dtype=np.intp)
        ordered_sizes = sizes[order]
        if eos_token_id is None:
            views = pa.ListViewArray.from_arrays(offsets[order], ordered_sizes, column.values)
            packed = views.flatten()
        else:
            packed = _gather_with_eos(column.values, offsets[order], ordered_sizes, raw_sizes[order], eos_token_id)
        token_offsets = np.cumsum([0, *row_lengths], dtype=np.int32)
        document_offsets = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int32)
    return pa.record_batch(
        [pa.ListArray.from_arrays(token_offsets, packed), pa.ListArray.from_arrays(document_offsets, ordered_sizes)],
        names=["input_ids", "seq_lengths"],
    )
