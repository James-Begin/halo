#!/usr/bin/env python
"""Parity with TRL for raw Arrow best-fit decreasing packing."""

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline.document_packing import pack_bfd_documents


@pytest.mark.parametrize("seq_length", [1, 7, 32])
@pytest.mark.parametrize("layout", ["contiguous", "slice", "chunks"])
@pytest.mark.parametrize("eos_token_id", [None, 123456])
def test_raw_document_packing_matches_trl_with_ties_and_truncation(seq_length, layout, eos_token_id):
    sizes = np.array([3, 2, 0, 6, 6, 3, 3, 1, 1, 7, 49, 0, 12, 8, 12, 3, 2, 1], dtype=np.int32)
    offsets = np.cumsum([0, *sizes], dtype=np.int32)
    column = pa.ListArray.from_arrays(offsets, np.arange(offsets[-1], dtype=np.int32))
    if layout == "slice":
        column = column.slice(1, len(column) - 2)
    elif layout == "chunks":
        column = pa.chunked_array([column.slice(1, 8), column.slice(9, len(column) - 10)])
    documents = pa.table({"input_ids": column})

    eager = documents
    if eos_token_id is not None:
        rows = [row + [eos_token_id] for row in column.to_pylist()]
        eager = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    packed = pack_bfd_documents(documents, seq_length, eos_token_id=eos_token_id)
    assert pa.Table.from_batches([packed]).equals(_pack_bfd(eager, seq_length))


def test_bfd_rejects_nonpositive_sequence_length():
    documents = pa.table({"input_ids": pa.array([[1]], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="positive sequence length"):
        pack_bfd_documents(documents, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
