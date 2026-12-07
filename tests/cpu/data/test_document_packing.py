#!/usr/bin/env python
"""Parity with TRL for raw Arrow best-fit decreasing packing, in its C build and its Python fallback."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline import document_packing
from halo.data.pipeline.document_packing import pack_bfd_documents
from halo.kernels.launch_library import LaunchLibrary

_SOURCE = Path(document_packing.__file__).with_name("csrc") / "document_packing.c"


@pytest.fixture(scope="module")
def compiled():
    return LaunchLibrary(_SOURCE, document_packing._SIGNATURES)


@pytest.fixture(params=["c", "python"])
def implementation(request, compiled, monkeypatch):
    monkeypatch.setattr(document_packing, "_library", compiled if request.param == "c" else None)
    return request.param


@pytest.mark.parametrize("seq_length", [1, 7, 32])
@pytest.mark.parametrize("layout", ["contiguous", "slice", "chunks"])
@pytest.mark.parametrize("eos_token_id", [None, 123456])
def test_raw_document_packing_matches_trl_with_ties_and_truncation(implementation, seq_length, layout, eos_token_id):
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


@pytest.mark.parametrize("eos_token_id", [None, 7])
def test_c_and_python_packing_agree_on_random_documents(compiled, monkeypatch, eos_token_id):
    rng = np.random.default_rng(0)
    for _ in range(150):
        sizes = rng.choice([0, 1, 2, 5, 50, 300, 2000, 5000], size=int(rng.integers(0, 800)))
        sizes = (sizes * rng.random(len(sizes))).astype(np.int32)
        offsets = np.cumsum([0, *sizes], dtype=np.int32)
        column = pa.ListArray.from_arrays(offsets, rng.integers(0, 1000, size=offsets[-1]).astype(np.int32))
        documents = pa.table({"input_ids": column.slice(1) if len(column) > 1 else column})
        seq_length = int(rng.choice([1, 2, 7, 64, 100, 4096]))
        packed = {}
        for name, library in (("c", compiled), ("python", None)):
            monkeypatch.setattr(document_packing, "_library", library)
            packed[name] = pack_bfd_documents(documents, seq_length, eos_token_id=eos_token_id)
        assert packed["c"].equals(packed["python"])


def test_bfd_rejects_nonpositive_sequence_length():
    documents = pa.table({"input_ids": pa.array([[1]], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="positive sequence length"):
        pack_bfd_documents(documents, 0)
    with pytest.raises(ValueError, match="positive sequence length"):
        pack_bfd_documents(documents, (1 << 31))


def test_bfd_guards_reject_nulls_and_out_of_range_eos_and_handle_empty(implementation):
    empty = pa.table({"input_ids": pa.array([], type=pa.list_(pa.int32()))})
    packed = pack_bfd_documents(empty, 8, eos_token_id=2)
    assert packed.num_rows == 0

    with_null_row = pa.table({"input_ids": pa.array([[1, 2], None], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="non-null"):
        pack_bfd_documents(with_null_row, 8)

    with_null_val = pa.table({"input_ids": pa.array([[1, None]], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="non-null"):
        pack_bfd_documents(with_null_val, 8)

    valid = pa.table({"input_ids": pa.array([[1, 2]], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="eos_token_id"):
        pack_bfd_documents(valid, 8, eos_token_id=(1 << 31))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
