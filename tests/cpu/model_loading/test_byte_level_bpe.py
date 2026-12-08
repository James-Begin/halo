#!/usr/bin/env python3
"""Halo's C BPE against Hugging Face Tokenizers: small Tekken-, o200k- and Qwen-split byte-level BPEs (Qwen's with NFC)
and a SentencePiece-style one trained here, adversarial and random strings through every encode path, the files it must
refuse, and the generated Unicode tables."""

import json
import os
import random
import subprocess
import sys

import awkward as ak
import pyarrow as pa
import pytest
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)

from halo.model_loading import byte_level_bpe as bpe

CORPUS = [
    "The quick brown fox jumps over the lazy dog. HTTP/2 and IPv6 addresses like 2001:db8::1 // comments\n",
    "Ünïcödé ÀBC naïve façade 東京タワー 서울 Привет мир ǅungla ΑΒΓ αβγ 😀🚀 à́b\r\n\r\n",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   \n12345 3.14 -----====\n",
]
SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]", "<SPECIAL_10>"]
PROBES = [
    "",
    " ",
    "<s>[INST]hi</s>",
    "a<s",
    "</s",
    "<s><s>[INST][/INST]",
    "  \n\n  x",
    "x   ",
    "\r\n\r\n",
    "\t  　x",
    "\x85   x\x0b\x0c",
    "don't DON'T",
    "it's IT'S It'S we're WE'Re they've I'm we'll he'd x'ſ xſ'ſ 'll 's'",
    "a' a'r a'v a're a've a'l a'll a'lL a'x a'ſt a'é ab'\u0301s",
    "café's naïve'S ǅ're Ab'D 1's _'s",
    "a//b///\n/",
    "-----====\n",
    "́abc",
    "ǅungla ǅUNGLA",
    "ABCdef ABC abc aBC",
    "1234567890",
    "1 12 123 1234 12345 1234567 12٣4 ١٢٣٤٥ 12\u0301",
    "e\u0301 a\u0323\u0301 a\u0301\u0323 \u212b \u2126 \u0958 \ufb01 \u1100\u1161\u11a8 \uac00\u11a8 \u0344 x\u0300\u0315\u0300",
    "\u0301\u0301 \u1e0b\u0323 \u00c5\u0301 \u0fb3\u0f80 \U0001d15e \u2adc \u0f73 \uff76\uff9e",
    "\U0001d400\U0001d41a \U00010400\U00010428",
    "\U0002ebf0\U0002ebf0 \U00031350z",
    "😀😀 a",
    "日本語テキスト",
    "zz zzz",
    "a" * 70,
    "ab" * 100,
    " Ünïcödé" * 40,
    "x" * 5000 + "!",
    "\n" * 40 + " " * 40 + "y",
    "x> </y> </ a  b \u2581c\u2581 \u2581\u2581",
]
SENTENCEPIECE = "sentencepiece"
SPLITS = {"tekken": bpe.TEKKEN_SPLIT, "o200k": bpe.O200K_SPLIT, "qwen": bpe.QWEN_SPLIT, SENTENCEPIECE: SENTENCEPIECE}
POOL = "aZ09 \t\n\r/.-_'\"<>[]\u2581sSINTéÉ́̀东 　\U0001f600ǅ٣ \x85ſrRvVlLdDmMtTeE\u0301\u0323\u1100\u1161\u11a8Å"


def _train_sentencepiece(ignore_merges: bool) -> Tokenizer:
    """Gemma's layout: one word per segment (so merges span spaces), raw UTF-8 vocabulary and <0xXX> byte fallback."""
    tokenizer = Tokenizer(
        models.BPE(unk_token="<unk>", fuse_unk=True, byte_fallback=True, ignore_merges=ignore_merges)
    )
    tokenizer.normalizer = normalizers.Replace(" ", "\u2581")
    tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>"], show_progress=False)
    tokenizer.train_from_iterator([line for text in CORPUS for line in text.splitlines()] * 20, trainer)
    document = json.loads(tokenizer.to_str())
    vocab = document["model"]["vocab"]
    vocab.update({f"<0x{byte:02X}>": len(vocab) + byte for byte in range(256)})
    return Tokenizer.from_str(json.dumps(document))


def _train(ignore_merges: bool, split: str = bpe.TEKKEN_SPLIT) -> Tokenizer:
    if split == SENTENCEPIECE:
        tokenizer = _train_sentencepiece(ignore_merges)
        tokenizer.add_special_tokens(SPECIALS)
        tokenizer.add_tokens([AddedToken("zz", normalized=False)])
        return tokenizer
    tokenizer = Tokenizer(models.BPE(ignore_merges=ignore_merges))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(split), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    tokenizer.train_from_iterator(CORPUS * 20, trainer)
    tokenizer.add_special_tokens(SPECIALS)
    tokenizer.add_tokens([AddedToken("zz", normalized=False)])
    if split == bpe.QWEN_SPLIT:
        tokenizer.normalizer = normalizers.NFC()
    if split == bpe.O200K_SPLIT:  # as Muse Glimmer's file has it; raw-document encodes leave it out
        tokenizer.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", tokenizer.token_to_id("<s>"))]
        )
    return tokenizer


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture(scope="module")
def compiled(monkeypatch_module):
    monkeypatch_module.setenv("HALO_RAW_TEXT_GIGATOKEN", "1")
    monkeypatch_module.setattr(bpe, "_library", bpe._start_build())


def _random_texts(count: int) -> list[str]:
    rng = random.Random(0)
    return ["".join(rng.choice(POOL) for _ in range(rng.randint(0, 60))) for _ in range(count)]


@pytest.mark.parametrize("split", SPLITS.values(), ids=SPLITS.keys())
@pytest.mark.parametrize("ignore_merges", [True, False])
def test_ids_match_hugging_face_on_every_path(compiled, ignore_merges, split):
    reference = _train(ignore_merges, split)
    tokenizer = bpe.load_byte_level_bpe(reference.to_str().encode())
    assert tokenizer is not None
    assert tokenizer.vocab_size == reference.get_vocab_size()
    texts = PROBES + CORPUS + _random_texts(3000)
    expected = [encoding.ids for encoding in reference.encode_batch(texts, add_special_tokens=False)]
    assert [tokenizer.encode(text).tolist() for text in PROBES] == expected[: len(PROBES)]
    assert tokenizer.encode_batch(texts, parallel=False).to_list() == expected
    arrow = pa.array(texts)
    assert tokenizer.encode_batch(ak.from_arrow(arrow), parallel=True).to_list() == expected
    sliced = ak.from_arrow(arrow.slice(7, 500).cast(pa.large_string()))
    rows = tokenizer.encode_batch(sliced)
    assert rows.type.content.content == ak.types.NumpyType("uint32")
    assert rows.to_list() == expected[7:507]
    # Filtering nulls in Arrow leaves an all-valid bitmap; encode_batch must accept the resulting optional layout.
    nullable = pa.array([None, *texts[:16]], type=pa.large_string()).filter(pa.array([False] + [True] * 16))
    assert tokenizer.encode_batch(ak.from_arrow(nullable)).to_list() == expected[:16]


@pytest.mark.parametrize("split", SPLITS.values(), ids=SPLITS.keys())
def test_threads_filling_the_shared_piece_cache_encode_as_one_thread(compiled, split):
    """Every thread reads the one piece cache while each fills its own slots, from the first call on."""
    reference = _train(False, split)
    texts = (PROBES + CORPUS + _random_texts(500)) * 8  # each piece recurs in the documents of several threads
    expected = [encoding.ids for encoding in reference.encode_batch(texts, add_special_tokens=False)]
    tokenizer = bpe.load_byte_level_bpe(reference.to_str().encode())
    assert tokenizer.encode_batch(texts, parallel=True).to_list() == expected
    assert tokenizer.encode_batch(texts[::-1], parallel=True).to_list() == expected[::-1]


@pytest.mark.parametrize("split", SPLITS.values(), ids=SPLITS.keys())
def test_reference_payload_encodes_its_texts_as_the_whole_file_does(compiled, split):
    reference = _train(True, split)
    payload = json.dumps(json.loads(reference.to_str()), indent=1).encode()  # entries on their own lines too
    tokenizer = bpe.load_byte_level_bpe(payload)
    texts = PROBES[:12] + PROBES[22:24] + _random_texts(20)  # the NFC cases too: merges are kept by normalized text
    trimmed = Tokenizer.from_buffer(tokenizer.reference_payload(payload, texts))
    assert len(json.loads(trimmed.to_str())["model"]["merges"]) < len(json.loads(payload)["model"]["merges"])
    assert trimmed.get_vocab(with_added_tokens=True) == reference.get_vocab(with_added_tokens=True)
    assert trimmed.get_added_tokens_decoder() == reference.get_added_tokens_decoder()
    expected = [encoding.ids for encoding in reference.encode_batch(texts, add_special_tokens=False)]
    assert [encoding.ids for encoding in trimmed.encode_batch(texts, add_special_tokens=False)] == expected


def test_merges_whose_strings_look_like_entry_boundaries_load_alike(compiled):
    """Chunks of the merges array are parsed in parallel from guessed entry starts; strings holding '],[' and '","'
    put those guesses inside strings, and the encoder must still load every merge at its rank."""
    document = json.loads(_train_sentencepiece(False).to_str())
    vocab, merges = document["model"]["vocab"], document["model"]["merges"]
    for prefix in ("],[", '","'):
        for char in prefix:
            vocab.setdefault(char, len(vocab))
        token = prefix[0]
        for char in (prefix * 120)[1:]:  # most of the array's bytes, so most guesses land in these strings
            vocab.setdefault(char, len(vocab))
            merges.append([token, char])
            token += char
            vocab.setdefault(token, len(vocab))
    for form in ("list", "string"):
        if form == "string":
            document["model"]["merges"] = [" ".join(pair) for pair in merges if " " not in "".join(pair)]
        payload = json.dumps(document, indent=1).encode()
        reference = Tokenizer.from_buffer(payload)
        tokenizer = bpe.load_byte_level_bpe(payload)
        assert tokenizer is not None
        texts = ["],[" * 120, '","' * 50 + " a],[],", '"],["' * 9, *PROBES[:12]]
        expected = [encoding.ids for encoding in reference.encode_batch(texts, add_special_tokens=False)]
        assert tokenizer.encode_batch(texts).to_list() == expected


def test_guessed_chunk_starts_past_the_merges_array_are_no_merges(compiled):
    """Chunk starts are guessed over the rest of the file too; the chunk that reaches the array's ']' ends the merges."""
    document = json.loads(_train(False).to_str())
    payload = json.dumps(document).encode()
    reference = Tokenizer.from_buffer(payload)
    expected = [encoding.ids for encoding in reference.encode_batch(PROBES, add_special_tokens=False)]
    document["trailing"] = [pair[::-1] for pair in document["model"]["merges"]] * 4  # most guesses land in here
    tokenizer = bpe.load_byte_level_bpe(json.dumps(document).encode())
    assert tokenizer is not None
    assert tokenizer.encode_batch(PROBES).to_list() == expected


def test_a_merge_of_a_byte_fallback_token_keeps_sentencepiece_words_whole_at_text_boundaries(compiled):
    """A merge that joins a byte fallback token to text builds a name, such as '<0x9C>,', that no text shows."""
    document = json.loads(_train_sentencepiece(False).to_str())
    vocab = document["model"]["vocab"]
    vocab[","] = vocab.get(",", len(vocab))
    vocab["<0x9C>,"] = len(vocab)
    document["model"]["merges"].insert(0, ["<0x9C>", ","])
    payload = json.dumps(document).encode()
    texts = ["\u4e1c,", "a\u4e1c,b \u4e1c, x,y", *PROBES[:12]]  # U+4E1C is E4 B8 9C, outside the vocabulary
    expected = [
        encoding.ids for encoding in Tokenizer.from_buffer(payload).encode_batch(texts, add_special_tokens=False)
    ]
    assert vocab["<0x9C>,"] in expected[0]
    assert bpe.load_byte_level_bpe(payload).encode_batch(texts).to_list() == expected


def _variant(edit, split: str = bpe.TEKKEN_SPLIT) -> bytes:
    document = json.loads(_train(True, split).to_str())
    edit(document)
    return json.dumps(document).encode()


def _pattern(document):
    document["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = bpe.TEKKEN_SPLIT.replace(
        r"\p{N}|", r"\p{N}{1,3}|"
    )


def _normalizer(document):
    document["normalizer"] = {"type": "NFKC"}


def _stripped_special(document):
    document["added_tokens"][0]["lstrip"] = True


def _byte_fallback(document):
    document["model"]["byte_fallback"] = True


def _missing_byte(document):
    vocab = document["model"]["vocab"]
    del vocab["Ā"]  # byte 0x00 in the byte-level alphabet


def _missing_fallback(document):
    del document["model"]["vocab"]["<0x00>"]


def _fallback_across_a_space(document):  # a merge of fallback tokens no text shows; the word split could not see it
    document["model"]["vocab"]["<0x41>\u2581"] = len(document["model"]["vocab"])


def _non_merge_element(document):  # the parse would stop here and drop the merges after it
    merges = document["model"]["merges"]
    merges.insert(len(merges) // 2, 1)


def _no_normalizer(document):
    document["normalizer"] = None


def _unknown_only(document):
    document["model"]["byte_fallback"] = False


@pytest.mark.parametrize(
    "edit", [_pattern, _normalizer, _stripped_special, _byte_fallback, _missing_byte, _non_merge_element]
)
def test_files_it_cannot_reproduce_are_refused(compiled, edit):
    assert bpe.load_byte_level_bpe(_variant(edit)) is None


@pytest.mark.parametrize("edit", [_missing_fallback, _fallback_across_a_space, _no_normalizer, _unknown_only])
def test_sentencepiece_files_it_cannot_reproduce_are_refused(compiled, edit):
    assert bpe.load_byte_level_bpe(_variant(lambda document: None, SENTENCEPIECE)) is not None
    assert bpe.load_byte_level_bpe(_variant(edit, SENTENCEPIECE)) is None


def test_nothing_compiles_when_opted_out(monkeypatch):
    monkeypatch.setenv("HALO_RAW_TEXT_GIGATOKEN", "0")
    assert bpe._start_build() is None
    monkeypatch.delenv("HALO_RAW_TEXT_GIGATOKEN", raising=False)
    monkeypatch.setenv("HALO_BYTE_LEVEL_BPE", "0")
    assert bpe._start_build() is None


@pytest.mark.parametrize("split", [bpe.O200K_SPLIT, bpe.QWEN_SPLIT], ids=["o200k", "qwen"])
def test_unicode_tables_match_tokenizers_across_version_boundaries(compiled, split):
    """Rust ``tokenizers`` uses a newer Unicode version for regex classes (e.g. Unicode 16.0 Garay digits) and an older
    table for NFC combining classes (e.g. Arabic Extended-A and Lao marks) than Python 3.12's ``unicodedata``."""
    reference = _train(False, split)
    tokenizer = bpe.load_byte_level_bpe(reference.to_str().encode())
    assert tokenizer is not None
    # Characters where Python 3.12 Unicode 15.0 disagrees with tokenizers' regex or NFC normalizer.
    probes = [
        "1\U00010d40234",  # Garay digit U+10D40 (Unicode 16.0 \p{N}) inside o200k \p{N}{1,3}
        "!!\u1c89 !!\U0002ebf0 !!\u0897",  # Unicode 15.1/16.0 \p{Lu}, \p{Lo}, \p{M}
        "\u0eb8\u0eba \u0898\u0899 \u1ac1\u1ac3 \u1dc2\u1dfa",  # ccc=0 in tokenizers NFC, nonzero in Unicode 15.0
        "\U00010f48\U00010f4b \U00011839\U0001183a \U0001e4ec\U0001e4ee",
        "\U00011935\U00011930 \U00011938",  # Dives Akuru composition absent from tokenizers NFC
    ]
    expected = [encoding.ids for encoding in reference.encode_batch(probes, add_special_tokens=False)]
    assert tokenizer.encode_batch(probes, parallel=False).to_list() == expected
    assert tokenizer.encode_batch(probes, parallel=4).to_list() == expected


def test_unicode_table_generator_runs_standalone(tmp_path):
    csrc = bpe._SOURCE.parent
    output = tmp_path / "unicode_classes.h"
    subprocess.run([sys.executable, str(csrc / "generate_unicode_classes.py"), str(output)], check=True)
    text = output.read_text()
    assert "#define UNICODE_CLASS_RANGES " in text
    assert "#define UNICODE_COMPOSITIONS_COUNT " in text


def test_bpe_guards_reject_embedded_nul_negative_special_id_and_empty_batch(compiled):
    reference = _train(False, bpe.QWEN_SPLIT)
    payload = reference.to_str().encode()
    assert bpe.load_byte_level_bpe(payload + b"\x00") is None

    def _negative_special(document):
        document["added_tokens"] = [
            {"id": -1, "content": "<bad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
        ]

    assert bpe.load_byte_level_bpe(_variant(_negative_special)) is None

    tokenizer = bpe.load_byte_level_bpe(payload)
    assert tokenizer is not None
    assert tokenizer.encode_batch([], parallel=2).to_list() == []
    assert tokenizer.encode_batch(["", ""], parallel=2).to_list() == [[], []]


def test_a_bare_install_imports_the_bake_with_the_encoder_off():
    # awkward comes with the gigatoken extra; with neither installed the bake still imports and falls back.
    code = (
        "import sys\n"
        "sys.modules['awkward'] = sys.modules['gigatoken'] = None\n"
        "import halo.data.preprocessed.parquet_text\n"
        "from halo.model_loading import byte_level_bpe, tokenizer_backend\n"
        "assert byte_level_bpe._library is None and tokenizer_backend.gigatoken is None\n"
    )
    env = {**os.environ, "HALO_RAW_TEXT_GIGATOKEN": "1", "HALO_BYTE_LEVEL_BPE": "1"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
