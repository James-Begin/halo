"""Streamed raw-text artifacts must train the same rows as eager preparation."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk

from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.parquet_text import find_parquet_text_source
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


@pytest.fixture
def model_dir(tmp_path):
    pytest.importorskip("gigatoken")
    directory = tmp_path / "model"
    load_cached_tokenizer(QWEN3_0_6B).save_pretrained(directory)
    (directory / "config.json").write_text('{"model_type":"qwen3"}')
    return str(directory)


@pytest.mark.parametrize(
    ("strategy", "workers", "eos"), [("bfd", 3, True), ("bfd_split", 2, False), ("wrapped", 1, True)]
)
def test_streamed_rows_match_the_eager_artifact(tmp_path, monkeypatch, model_dir, strategy, workers, eos):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HALO_RAW_TEXT_GIGATOKEN", raising=False)
    # A whole rejected input batch, then more than one surviving pack unit and a partial tail.
    texts = [None, ""] * 513 + [" 東京🚀", "abc\x00def", None, "x" * 128, "<|im_end|>", " ", "\n"] * 211
    table = pa.table({"body": pa.array(texts, type=pa.large_string()), "labels": [17] * len(texts)})
    parquet = tmp_path / "corpus.parquet"
    pq.write_table(table, parquet, row_group_size=117)
    eager = tmp_path / "source"
    Dataset(table).save_to_disk(str(eager))
    config = PreprocessingConfig(
        model_name_or_path=model_dir,
        mode="text",
        text_field="body",
        tokenizer_backend="gigatoken",
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=workers,
        max_length=7,
        append_eos=eos,
    )
    results = []
    for name, src in (("eager", str(eager)), ("stream", f"file://{parquet}")):
        dest = str(tmp_path / name)
        run_dataset_preparation(PrepareDatasetArguments(input=src, output=dest), config)
        rows = load_from_disk(dest)["train"]
        meta = load_preprocessed_metadata(dest)
        results.append((rows.with_format("arrow")[:], rows.features, rows.split, meta.config, meta.total_train_examples))
    assert results[0][0].num_rows > 0
    assert results[0] == results[1]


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
