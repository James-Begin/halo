"""Best-fit decreasing packing for a raw Arrow token column."""

from bisect import bisect_left, insort
from collections import deque
from itertools import chain

import numpy as np
import pyarrow as pa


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


def pack_bfd_documents(documents: pa.Table, seq_length: int, *, eos_token_id: int | None = None) -> pa.RecordBatch:
    """Pack a raw int32 token column in TRL BFD order, truncating overflow and preserving document lengths."""
    if seq_length < 1:
        raise ValueError("Best-fit decreasing packing requires a positive sequence length.")
    chunks = documents["input_ids"]
    column = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
    offsets = column.offsets.to_numpy()
    raw_sizes = np.minimum(np.diff(offsets), seq_length)
    sizes = raw_sizes + (raw_sizes < seq_length) if eos_token_id is not None else raw_sizes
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
