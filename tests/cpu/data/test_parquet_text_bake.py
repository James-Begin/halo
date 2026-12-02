"""Streamed raw-text artifacts must train the same rows as eager preparation."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_from_disk

from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.parquet_text import find_parquet_text_source
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from tests.common.models import MISTRAL3_119B_MOE, PINNED_REVISIONS, QWEN3_0_6B
from tests.common.tokenizers import load_cached_config, load_cached_tokenizer


@pytest.fixture
def model_dir(tmp_path, request):
    pytest.importorskip("gigatoken")
    model = getattr(request, "param", QWEN3_0_6B)
    revision = PINNED_REVISIONS.get(model)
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
    # A whole rejected input batch, then more than one surviving pack unit and a partial tail.
    texts = [None, ""] * 513 + [" 東京🚀", "abc\x00def", None, "x" * 128, "<|im_end|> [INST]", " ", "\n"] * 211
    table = pa.table({"body": pa.array(texts, type=pa.large_string()), "labels": [17] * len(texts)})
    parquet = tmp_path / "corpus.parquet"
    pq.write_table(table, parquet, row_group_size=117)
    results = []
    source = f"file://{parquet}"
    for name, backend in (("eager", "hf"), ("stream", "gigatoken")):
        monkeypatch.setenv("HALO_RAW_TEXT_GIGATOKEN", "1" if name == "stream" else "0")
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
