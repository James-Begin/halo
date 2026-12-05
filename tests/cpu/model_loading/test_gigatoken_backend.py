#!/usr/bin/env python3
"""The gigatoken tokenizer backend. Equivalence-probe tests drive a fake backend, so the guard is pinned without the
optional extra."""

import json
import pickle
import shutil

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import AutoTokenizer
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.distributed.tensor_parallel.hf_plan import is_input_embedding_tp_sharded
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading import tokenizer_file as tf
from halo.model_loading import tokenizer_file_reference as tfr
from halo.model_loading.tokenizer_backend import (
    TOKENIZER_BACKENDS,
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_file import UnsupportedFileDocumentTokenizer, open_file_document_tokenizer
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from tests.common.models import MISTRAL3_119B_MOE, PINNED_REVISIONS, QWEN2_5_VL_3B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_processor, load_cached_tokenizer

MODEL_NAME = QWEN3_0_6B
VLM_MODEL_NAME = QWEN2_5_VL_3B
VLM_MODEL_REVISION = PINNED_REVISIONS[QWEN2_5_VL_3B]


class PreprocessingArgsStub:
    pad_token = bos_token = eos_token = chat_template = added_special_tokens = reasoning_effort_field = None
    force_chat_template = False

    def __init__(self, tokenizer_backend: str) -> None:
        self.tokenizer_backend = tokenizer_backend


CONVERSATIONS = [
    [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you! Ünïcodé 🚀"},
    ],
    [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 equals 4."},
    ],
]


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="tokenizer_backend"):
        resolve_tokenizer_backend(object(), "typo")


def test_hf_backend_is_passthrough():
    """No wrapping, no probes."""
    sentinel = object()
    assert resolve_tokenizer_backend(sentinel, "hf") is sentinel


def test_file_document_tokenizer_matches_transformers_and_defers_mutations(tmp_path, monkeypatch):
    pytest.importorskip("gigatoken")
    revision = PINNED_REVISIONS[MISTRAL3_119B_MOE]
    hf_tokenizer = load_cached_tokenizer(MISTRAL3_119B_MOE, revision=revision)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        cached = try_to_load_from_cache(MISTRAL3_119B_MOE, name, revision=revision)
        assert isinstance(cached, str)
        shutil.copyfile(cached, tmp_path / name)
    tekken = tmp_path / "tekken.json"
    tekken.touch()
    monkeypatch.setattr(tf, "is_mistral_common_available", lambda: True)
    assert _file_tokenizer(tmp_path) is None
    monkeypatch.setattr(tf, "is_mistral_common_available", lambda: False)

    texts = ["a document with words", " 東京🚀", "[INST] example", " \\n"]
    expected = [
        hf_tokenizer(text, add_special_tokens=False)["input_ids"][:3] + [hf_tokenizer.eos_token_id] for text in texts
    ]
    with open_file_document_tokenizer(str(tmp_path)) as tokenizer:
        assert tokenizer is not None
        assert len(tokenizer) == len(hf_tokenizer)
        assert tokenizer.eos_token_id == hf_tokenizer.eos_token_id
        actual = tokenizer.encode_document_ids(texts, 3, tokenizer.eos_token_id, parallel=False)
        assert actual.to_pylist() == expected
        clipped = tokenizer.encode_document_ids(pa.array(texts[:2] + [""]), 3, None, parallel=False)
        assert clipped.to_pylist() == [ids[:-1] for ids in expected[:2]]
        empty_documents = tokenizer.encode_document_ids(texts, 0, None, parallel=False, keep_empty=True)
        assert empty_documents.to_pylist() == [[] for _ in texts]

    settings_path = tmp_path / "tokenizer_config.json"
    settings = json.loads(settings_path.read_bytes())
    settings["split_special_tokens"] = True
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    assert _file_tokenizer(tmp_path) is None

    del settings["split_special_tokens"]
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    (tmp_path / "added_tokens.json").write_text('{"legacy special": 131072}', encoding="utf-8")
    assert _file_tokenizer(tmp_path) is None

    # With an added_tokens_decoder Transformers ignores the legacy files, and adds the decoder's tokens again.
    first = json.loads((tmp_path / "tokenizer.json").read_text())["added_tokens"][0]
    entry = {field: first[field] for field in ("content", "single_word", "lstrip", "rstrip", "normalized", "special")}
    settings.update(tokenizer_class="PreTrainedTokenizerFast", added_tokens_decoder={str(first["id"]): entry})
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    assert _file_tokenizer(tmp_path) is not None
    entry["lstrip"] = not entry["lstrip"]
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(UnsupportedFileDocumentTokenizer):
        _file_tokenizer(tmp_path)

    # Transformers adds each named special again with default flags.
    del settings["added_tokens_decoder"]
    (tmp_path / "added_tokens.json").unlink()
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    model = json.loads((tmp_path / "tokenizer.json").read_text())
    for token in model["added_tokens"]:
        if token["content"] == hf_tokenizer.eos_token:
            token["lstrip"] = True
    (tmp_path / "tokenizer.json").write_text(json.dumps(model), encoding="utf-8")
    with pytest.raises(UnsupportedFileDocumentTokenizer):
        _file_tokenizer(tmp_path)


def test_file_document_tokenizer_checks_a_rebuilt_pipeline(tmp_path):
    """Qwen2Tokenizer rebuilds its pipeline from the file's vocabulary and merges, and adds back only the configured
    tokens: the direct build must match what the class builds."""
    pytest.importorskip("gigatoken")
    hf_tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        cached = try_to_load_from_cache(QWEN3_0_6B, name)
        assert isinstance(cached, str)
        shutil.copyfile(cached, tmp_path / name)
    assert json.loads((tmp_path / "tokenizer_config.json").read_text())["tokenizer_class"] == "Qwen2Tokenizer"
    texts = ["a document with words", " 東京🚀\u00e9", "<|im_start|>user<think>x</think>"]
    with open_file_document_tokenizer(str(tmp_path)) as tokenizer:
        assert tokenizer is not None
        actual = tokenizer.encode_document_ids(texts, 64, None, parallel=False)
        assert actual.to_pylist() == hf_tokenizer(texts, add_special_tokens=False)["input_ids"]

    original = (tmp_path / "tokenizer.json").read_text()
    pipeline = json.loads(original)
    pipeline["normalizer"] = None
    (tmp_path / "tokenizer.json").write_text(json.dumps(pipeline), encoding="utf-8")
    with pytest.raises(UnsupportedFileDocumentTokenizer):
        _file_tokenizer(tmp_path)

    # The class keeps no added token its configuration does not name.
    pipeline = json.loads(original)
    last = pipeline["added_tokens"][-1]
    pipeline["added_tokens"].append({**last, "id": last["id"] + 1, "content": "<|unconfigured|>"})
    (tmp_path / "tokenizer.json").write_text(json.dumps(pipeline), encoding="utf-8")
    with pytest.raises(UnsupportedFileDocumentTokenizer):
        _file_tokenizer(tmp_path)

    # Without an eos_token the class supplies its own, which the direct loader would never append.
    (tmp_path / "tokenizer.json").write_text(original, encoding="utf-8")
    settings = json.loads((tmp_path / "tokenizer_config.json").read_text())
    del settings["eos_token"]
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    assert AutoTokenizer.from_pretrained(str(tmp_path)).eos_token == "<|endoftext|>"
    assert _file_tokenizer(tmp_path) is None


def test_rebuilt_pipeline_leaves_a_constructor_it_cannot_call_to_transformers(monkeypatch):
    class NeedsVocabulary(TokenizersBackend):
        def __init__(self, vocab, merges, **kwargs):
            super().__init__(**kwargs)

    monkeypatch.setattr(tf, "tokenizer_class_from_name", lambda name: NeedsVocabulary)
    assert tf._rebuilt_pipeline({"tokenizer_class": "NeedsVocabulary"}) is None


def test_a_failed_native_load_ends_the_waiting_reference_child(tmp_path, monkeypatch):
    """The child starts before the native load and waits for its snapshot; a load that raises must not leave the
    caller waiting on it."""
    pytest.importorskip("gigatoken")
    revision = PINNED_REVISIONS[MISTRAL3_119B_MOE]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        cached = try_to_load_from_cache(MISTRAL3_119B_MOE, name, revision=revision)
        assert isinstance(cached, str)
        shutil.copyfile(cached, tmp_path / name)
    monkeypatch.setattr(tf, "is_mistral_common_available", lambda: False)

    def fail(payload):
        raise MemoryError("native load")

    monkeypatch.setattr(tf, "load_byte_level_bpe", fail)
    with pytest.raises(MemoryError, match="native load"):
        _file_tokenizer(tmp_path)


def _file_tokenizer(directory):
    with open_file_document_tokenizer(str(directory)) as tokenizer:
        return tokenizer


def test_vlm_processor_backend_parity():
    """Image pads included, with pixel_values and grid identical."""
    pytest.importorskip("gigatoken")

    processor = load_cached_processor(VLM_MODEL_NAME, revision=VLM_MODEL_REVISION)

    img = Image.fromarray(np.full((64, 64, 3), [100, 150, 200], dtype=np.uint8))
    conv = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color? Ünïcodé 🚀"}]},
        {"role": "assistant", "content": "Blue-ish."},
    ]
    text = processor.apply_chat_template(conv, tokenize=False)
    base = processor(text=[text], images=[img], return_tensors="pt")

    install_processor_backend(processor, "gigatoken")
    swapped = processor(text=[text], images=[img], return_tensors="pt")

    assert swapped["input_ids"].tolist() == base["input_ids"].tolist()
    assert (swapped["pixel_values"] == base["pixel_values"]).all()
    assert swapped["image_grid_thw"].tolist() == base["image_grid_thw"].tolist()


def test_proxy_matches_hf_tokenizer():
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    rendered = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    for text in (rendered, "plain text with numbers 12345", "Ünïcodé — em—dash… 🚀🔥"):
        for add_special_tokens in (False, True):
            expected = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            actual = list(proxy(text, add_special_tokens=add_special_tokens)["input_ids"])
            assert actual == expected, f"proxy diverges on {text[:40]!r}"

    expected = tokenizer(rendered, truncation=True, max_length=16)["input_ids"]
    actual = list(proxy(rendered, truncation=True, max_length=16)["input_ids"])
    assert actual == expected, "proxy diverges under truncation"

    # The dataset cache fingerprint reads these off the tokenizer.
    assert proxy.name_or_path == tokenizer.name_or_path
    assert proxy.vocab_size == tokenizer.vocab_size
    assert len(proxy) == len(tokenizer)
    assert proxy.chat_template == tokenizer.chat_template
    assert proxy.eos_token_id == tokenizer.eos_token_id


def test_proxy_pickle_roundtrip():
    """datasets.map workers pickle the processor closure; the Rust backend is dropped and rebuilt lazily."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    restored = pickle.loads(pickle.dumps(proxy))
    text = tokenizer.apply_chat_template(CONVERSATIONS[1], tokenize=False)
    assert list(restored(text)["input_ids"]) == tokenizer(text)["input_ids"]


def test_proxy_transparency():
    """Attribute writes must reach the wrapped tokenizer so its bound methods see them."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    assert isinstance(proxy, type(tokenizer))

    original_side = tokenizer.padding_side
    proxy.padding_side = "left"
    assert tokenizer.padding_side == "left"
    tokenizer.padding_side = original_side

    assert resolve_tokenizer_backend(proxy, "gigatoken") is proxy


def test_configure_run_tokenizer_resolves_backend():
    """The single seam through which every training script gets the proxy."""
    pytest.importorskip("gigatoken")

    tokenizer = load_cached_tokenizer(MODEL_NAME)
    hf_args = PreprocessingArgsStub("hf")
    assert (
        configure_run_tokenizer(hf_args, None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded)
        is tokenizer
    )

    proxy = configure_run_tokenizer(
        PreprocessingArgsStub("gigatoken"), None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded
    )
    assert type(proxy) is GigatokenTokenizerProxy
    text = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    assert list(proxy(text)["input_ids"]) == tokenizer(text)["input_ids"]


@pytest.mark.parametrize("mode", ["chat", "text"])
def test_tokenize_dataset_backend_parity(mode):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    if mode == "chat":
        dataset = Dataset.from_dict({"conversation": CONVERSATIONS})
        # The config default is the training-side "prompt"; this fixture names its column otherwise.
        extra = {"conversation_field": "conversation"}
    else:
        dataset = Dataset.from_dict({"text": ["A raw pretraining document.\n\nWith newlines.", "Another one. 🚀"]})
        extra = {"mode": "text"}

    results = {}
    for backend in TOKENIZER_BACKENDS:
        config = PreprocessingConfig(
            model_name_or_path=MODEL_NAME,
            max_length=512,
            tokenizer_backend=backend,
            **extra,
        )
        tokenized = tokenize_dataset(dataset, tokenizer, config)
        results[backend] = tokenized[:]

    assert results["gigatoken"]["input_ids"] == results["hf"]["input_ids"]
    assert results["gigatoken"] == results["hf"], "the backends baked different columns"


class _FakeGigatoken:
    """``corrupt=None`` is a faithful backend."""

    def __init__(self, corrupt=None):
        self._corrupt = corrupt
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                self._hf = hf

            def as_hf(self):
                def _encode(text, **kwargs):
                    out = dict(self._hf(text, **kwargs))
                    if outer._corrupt is not None:
                        out["input_ids"] = outer._corrupt(list(out["input_ids"]), kwargs)
                    return out

                return _encode

        self.Tokenizer = Tokenizer


def test_a_faithful_backend_is_accepted_without_the_package(monkeypatch):
    """Anti-vacuity: a verifier rejecting everything could not pass both tests."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert type(resolved) is tb.GigatokenTokenizerProxy


def test_a_backend_that_diverges_only_under_truncation_is_rejected(monkeypatch):
    """One token off at the ``max_length`` boundary silently shifts every label in a packed dataset."""
    monkeypatch.setattr(
        tb, "gigatoken", _FakeGigatoken(corrupt=lambda ids, kw: ids[:-1] if kw.get("truncation") and ids else ids)
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_backend_that_diverges_on_special_tokens_is_rejected(monkeypatch):
    """Mishandled BOS/EOS shifts every sequence by one token."""
    monkeypatch.setattr(
        tb,
        "gigatoken",
        _FakeGigatoken(corrupt=lambda ids, kw: ([0] + ids) if kw.get("add_special_tokens") else ids),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_the_reference_vocabulary_counts_an_added_token_the_model_holds_once():
    reference = Tokenizer(BPE({"a": 0, "b": 1, "ab": 2}, [("a", "b")]))
    reference.add_special_tokens(["b", "<x>", "<y>"])
    assert reference.get_vocab_size() == 5
    assert tfr._vocabulary_size(reference) == 5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
