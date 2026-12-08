"""Halo's BPE encoder (``csrc/byte_level_bpe.c``) for raw-text bakes of byte-level tokenizer.json files that split on
the Tekken, the o200k or Qwen's regex (optionally after NFC), and of SentencePiece-style ones with byte fallback. Under
``HALO_RAW_TEXT_GIGATOKEN`` the source compiles in the background from import (``LaunchLibrary``); the object it loads
mirrors the Gigatoken calls ``encode_gigatoken_documents`` makes."""

from __future__ import annotations

import ctypes
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

from halo.env import env_flag
from halo.hardware import available_cpu_count
from halo.kernels.launch_library import LaunchLibrary

try:
    import awkward as ak
except ImportError:  # the gigatoken extra brings it; without it the encoder stays off
    ak = None

TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)
O200K_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SOURCE = Path(__file__).with_name("csrc") / "byte_level_bpe.c"
_UNICODE_GENERATOR = Path(__file__).with_name("csrc") / "generate_unicode_classes.py"
_MODEL_KEY = re.compile(rb'"model"\s*:\s*\{')
_VOCAB_KEY = re.compile(rb'"vocab"\s*:\s*\{')
_MERGES_KEY = re.compile(rb'"merges"\s*:\s*\[')
_INT32_MAX = (1 << 31) - 1
_SENTENCEPIECE = 3  # SPLIT_NONE in the C source
# The pre-tokenizer of each split the encoder implements, without ByteLevel's trim_offsets (it moves offsets, never
# IDs) -> the split's mode in the C source.
_PRE_TOKENIZERS = {
    json.dumps(
        {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
        sort_keys=True,
    ): mode
    for mode, split in enumerate((TEKKEN_SPLIT, O200K_SPLIT, QWEN_SPLIT))
} | {  # SentencePiece-style: a no-op after its normalizer
    json.dumps(
        {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
        sort_keys=True,
    ): _SENTENCEPIECE
}
_NORMALIZERS = {None: 0, json.dumps({"type": "NFC"}): 1}
_SENTENCEPIECE_NORMALIZER = json.dumps(
    {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}, sort_keys=True
)
_MODEL_HEAD = {"type": "BPE", "dropout": None, "unk_token": None, "fuse_unk": False, "byte_fallback": False}
# Every byte has its <0xXX> token, checked at load, so the unknown token never appears.
_SENTENCEPIECE_HEAD = {"type": "BPE", "dropout": None, "byte_fallback": True}
_EMPTY_AFFIXES = ("continuing_subword_prefix", "end_of_word_suffix")  # None or "": either adds nothing
_ADDED_TOKEN_FLAGS = ("single_word", "lstrip", "rstrip", "normalized")


_POINTER = ctypes.c_void_p
_SIGNATURES = {
    "bpe_load": (
        _POINTER,
        [_POINTER, _POINTER, *[ctypes.c_int] * 3, _POINTER, _POINTER, _POINTER, ctypes.c_int, ctypes.c_int],
    ),
    "bpe_stat": (ctypes.c_long, [_POINTER, ctypes.c_int]),
    "bpe_merges_within": (ctypes.c_int64, [_POINTER, _POINTER, ctypes.c_int64, _POINTER, _POINTER]),
    "bpe_encode": (_POINTER, [_POINTER, _POINTER, _POINTER, ctypes.c_int64, ctypes.c_int]),
    "bpe_result_total": (ctypes.c_int64, [_POINTER]),
    "bpe_result_copy": (None, [_POINTER, _POINTER, _POINTER, ctypes.c_int]),
    "bpe_result_free": (None, [_POINTER]),
    "bpe_free": (None, [_POINTER]),
}


def _start_build() -> LaunchLibrary | None:
    if (
        ak is None
        or not env_flag("HALO_RAW_TEXT_GIGATOKEN", default=True)
        or not env_flag("HALO_BYTE_LEVEL_BPE", default=True)
    ):
        return None
    return LaunchLibrary(_SOURCE, _SIGNATURES, header=("unicode_classes.h", _UNICODE_GENERATOR))


# The compile runs while the rest of the bake imports.
_library = _start_build()


def _json_prefix(payload: bytes, start: int, end: int) -> dict | None:
    """The object opened at ``payload[start]`` up to the key at ``end``, closed early; ``None`` if malformed."""
    head = payload[start:end].rstrip().rstrip(b",") + b"}"
    try:
        value = json.loads(head)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _without_trim_offsets(value: object) -> object:
    if isinstance(value, dict):
        return {key: _without_trim_offsets(item) for key, item in value.items() if key != "trim_offsets"}
    return [_without_trim_offsets(item) for item in value] if isinstance(value, list) else value


def _added_tokens(header: dict) -> list[tuple[bytes, int]] | None:
    tokens = header.get("added_tokens") or []
    if not isinstance(tokens, list):
        return None
    if not all(
        isinstance(t, dict)
        and isinstance(t.get("content"), str)
        and isinstance(t.get("id"), int)
        and not isinstance(t.get("id"), bool)
        and 0 <= t["id"] <= _INT32_MAX
        for t in tokens
    ):
        return None
    if any(t.get(flag) for t in tokens for flag in _ADDED_TOKEN_FLAGS):
        return None
    return [(t["content"].encode(), t["id"]) for t in tokens]


class ByteLevelBPE:
    """A loaded tokenizer.json: ``encode``, ``encode_batch`` and ``vocab_size`` as Gigatoken's tokenizer has them."""

    def __init__(self, library: ctypes.CDLL, handle: int, vocab_size: int, merges_at: int) -> None:
        self._library = library
        self._handle: int | None = handle
        self.vocab_size = vocab_size
        self._merges_at = merges_at
        self._threads = available_cpu_count()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            self._library.bpe_free(handle)

    def encode(self, text: str) -> np.ndarray:
        data = np.frombuffer(text.encode(), dtype=np.uint8)
        tokens, _ = self._encode(data, np.array([0, len(data)], dtype=np.int64), 1)
        return tokens

    def encode_batch(self, texts: ak.Array | list[str], parallel: bool | int | None = None) -> ak.Array:
        """Token ids per document as an awkward ``var * uint32`` array; ``parallel=False`` runs on one thread and a
        positive integer caps the thread count."""
        if isinstance(texts, list):
            texts = ak.from_arrow(pa.array(texts, type=pa.large_string()))
        layout = ak.to_layout(texts)
        if isinstance(layout, (ak.contents.BitMaskedArray, ak.contents.ByteMaskedArray)):
            if ak.any(ak.is_none(texts)):
                raise TypeError(f"ByteLevelBPE.encode_batch takes non-null strings, not {texts.type}.")
            layout = layout.content[: len(layout)]
        if (
            not isinstance(layout, ak.contents.ListOffsetArray)
            or layout.parameter("__array__") != "string"
            or not isinstance(layout.content, ak.contents.NumpyArray)
        ):
            raise TypeError(f"ByteLevelBPE.encode_batch takes non-null strings, not {texts.type}.")
        offsets = np.ascontiguousarray(layout.offsets.data, dtype=np.int64)
        data = np.ascontiguousarray(layout.content.data, dtype=np.uint8)
        if len(offsets) < 1 or int(offsets[0]) < 0 or int(offsets[-1]) > len(data):
            raise ValueError("Invalid string offsets for ByteLevelBPE.encode_batch.")
        if len(offsets) > 1 and not bool(np.all(offsets[1:] >= offsets[:-1])):
            raise ValueError("Non-monotonic string offsets for ByteLevelBPE.encode_batch.")
        if parallel is False:
            threads = 1
        elif isinstance(parallel, int) and not isinstance(parallel, bool):
            threads = max(1, min(parallel, self._threads))
        else:
            threads = self._threads
        tokens, counts = self._encode(data, offsets, threads)
        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(counts), ak.contents.NumpyArray(tokens)))

    def reference_payload(self, payload: bytes, texts: list[str]) -> bytes:
        """The loaded ``payload`` keeping only the merges an encode of ``texts`` can use: Hugging Face Tokenizers builds
        it in a fraction of the time, and its IDs for ``texts``, vocabulary and added tokens stay the same."""
        text = np.ascontiguousarray(np.frombuffer("\n".join(texts).encode() or b"\0", dtype=np.uint8))
        spans = np.empty((max(self._library.bpe_stat(self._handle, 1), 1), 2), dtype=np.int64)
        close = ctypes.c_int64()
        count = self._library.bpe_merges_within(
            self._handle, text.ctypes.data, len(text), spans.ctypes.data, ctypes.byref(close)
        )
        start = self._merges_at
        if count < 0 or close.value <= 0 or start + close.value > len(payload):
            return payload
        kept = b",".join(payload[start + begin : start + end] for begin, end in spans[:count].tolist())
        return payload[: start + 1] + kept + payload[start + close.value :]

    def _encode(self, data: np.ndarray, offsets: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray]:
        count = len(offsets) - 1
        if count == 0:
            return np.empty(0, dtype=np.uint32), np.zeros(1, dtype=np.int64)
        result = self._library.bpe_encode(self._handle, data.ctypes.data, offsets.ctypes.data, count, threads)
        if not result:
            raise RuntimeError("bpe_encode failed (invalid offsets or allocation failure).")
        try:
            total = self._library.bpe_result_total(result)
            if total < 0:
                raise RuntimeError("bpe_result_total returned a negative token count.")
            tokens = np.empty(total, dtype=np.uint32)
            counts = np.empty(count + 1, dtype=np.int64)
            self._library.bpe_result_copy(result, tokens.ctypes.data, counts.ctypes.data, threads)
        finally:
            self._library.bpe_result_free(result)
        return tokens, counts


def load_byte_level_bpe(payload: bytes) -> ByteLevelBPE | None:
    """The tokenizer.json ``payload`` as a ``ByteLevelBPE``, or ``None`` when the encoder is off or does not cover the
    file (another split regex or normalizer, merges or added tokens it cannot reproduce)."""
    library = _library.load() if _library is not None else None
    if library is None or b"\x00" in payload:
        return None
    model = _MODEL_KEY.search(payload)
    if model is None:
        return None
    vocab = _VOCAB_KEY.search(payload, model.end())
    merges = _MERGES_KEY.search(payload, vocab.end()) if vocab else None
    header = _json_prefix(payload, 0, model.start())
    head = _json_prefix(payload, model.end() - 1, vocab.start()) if vocab else None
    if merges is None or header is None or head is None:
        return None
    added = _added_tokens(header)
    # The post-processor only adds special tokens, which raw-document encodes leave out.
    split = _PRE_TOKENIZERS.get(json.dumps(_without_trim_offsets(header.get("pre_tokenizer")), sort_keys=True))
    normalizer = header.get("normalizer")
    normalizer = normalizer if normalizer is None else json.dumps(normalizer, sort_keys=True)
    if split == _SENTENCEPIECE:
        nfc = 0 if normalizer == _SENTENCEPIECE_NORMALIZER else None
        model_head, free_keys = _SENTENCEPIECE_HEAD, {"unk_token", "fuse_unk"}
    else:
        nfc = _NORMALIZERS.get(normalizer)
        model_head, free_keys = _MODEL_HEAD, set()
    if (
        added is None
        or split is None
        or nfc is None
        or {key: head.get(key) for key in model_head} != model_head
        or any(head.get(key) for key in _EMPTY_AFFIXES)
        or head.keys() - {*model_head, *_EMPTY_AFFIXES, *free_keys, "ignore_merges"}
    ):
        return None
    special_data = np.ascontiguousarray(
        np.frombuffer(b"".join(content for content, _ in added) or b"\0", dtype=np.uint8)
    )
    special_offsets = np.ascontiguousarray(np.cumsum([0, *(len(content) for content, _ in added)], dtype=np.int64))
    special_ids = np.ascontiguousarray(np.array([token_id for _, token_id in added], dtype=np.int32))
    payload_buf = ctypes.c_char_p(payload)
    base = ctypes.cast(payload_buf, ctypes.c_void_p).value
    if not base:
        return None
    handle = library.bpe_load(
        base + vocab.end() - 1,
        base + merges.end() - 1,
        int(bool(head.get("ignore_merges"))),
        split,
        nfc,
        special_data.ctypes.data,
        special_offsets.ctypes.data,
        special_ids.ctypes.data,
        len(added),
        available_cpu_count(),
    )
    if not handle:
        return None
    try:
        vocab_entries = library.bpe_stat(handle, 0)
        tokenizer = ByteLevelBPE(
            library, handle, max(vocab_entries, int(special_ids.max(initial=-1)) + 1), merges.end() - 1
        )
    except Exception:
        library.bpe_free(handle)
        raise
    # Merges outside the vocabulary, non-byte-level entries, unmapped bytes and a word split that a SentencePiece entry
    # could cross unseen would all need Gigatoken's rules.
    if any(library.bpe_stat(handle, stat) for stat in (2, 3, 5, 7)):
        return None
    return tokenizer
