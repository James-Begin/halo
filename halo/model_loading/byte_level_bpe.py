"""Halo's byte-level BPE encoder (``csrc/byte_level_bpe.c``) for raw-text bakes of tokenizer.json files that split on
the Tekken regex. Under ``HALO_RAW_TEXT_GIGATOKEN`` the source compiles at import, in the background, into a fresh
temporary directory; the object it loads mirrors the Gigatoken calls ``encode_gigatoken_documents`` makes."""

from __future__ import annotations

import ctypes
import functools
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa

from halo.env import env_flag
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SOURCE = Path(__file__).with_name("csrc") / "byte_level_bpe.c"
_MODEL_KEY = re.compile(rb'"model"\s*:\s*\{')
_VOCAB_KEY = re.compile(rb'"vocab"\s*:\s*\{')
_MERGES_KEY = re.compile(rb'"merges"\s*:\s*\[')
_PRE_TOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": TEKKEN_SPLIT}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}
_MODEL_HEAD = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": False,
    "byte_fallback": False,
}
_ADDED_TOKEN_FLAGS = ("single_word", "lstrip", "rstrip", "normalized")


def _start_build() -> tuple[subprocess.Popen, Path] | None:
    if not env_flag("HALO_RAW_TEXT_GIGATOKEN") or not env_flag("HALO_BYTE_LEVEL_BPE", default=True):
        return None
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        logger.warning("No C compiler on PATH: raw-text bakes keep Gigatoken (HALO_BYTE_LEVEL_BPE).")
        return None
    library = Path(tempfile.mkdtemp(prefix="halo-byte-level-bpe-")) / "byte_level_bpe.so"
    command = [compiler, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(library), str(_SOURCE), "-lpthread"]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), library


# The compile runs while the rest of the bake imports; a launch never reuses another launch's library.
_build = _start_build()


@functools.cache
def _library() -> ctypes.CDLL | None:
    if _build is None:
        return None
    process, path = _build
    _, errors = process.communicate()
    if process.returncode:
        raise RuntimeError(f"Compiling byte_level_bpe.c failed ({process.returncode}): {errors.decode()[-2000:]}")
    library = ctypes.CDLL(str(path))
    shutil.rmtree(path.parent)
    pointer = ctypes.c_void_p
    library.bpe_load.restype = pointer
    library.bpe_load.argtypes = [pointer, pointer, ctypes.c_int, pointer, pointer, pointer, ctypes.c_int]
    library.bpe_stat.restype = ctypes.c_long
    library.bpe_stat.argtypes = [pointer, ctypes.c_int]
    library.bpe_encode.restype = pointer
    library.bpe_encode.argtypes = [pointer, pointer, pointer, ctypes.c_int64, ctypes.c_int]
    library.bpe_result_total.restype = ctypes.c_int64
    library.bpe_result_total.argtypes = [pointer]
    library.bpe_result_copy.argtypes = [pointer, pointer, pointer]
    library.bpe_result_free.argtypes = [pointer]
    library.bpe_free.argtypes = [pointer]
    return library


def _json_prefix(payload: bytes, start: int, end: int) -> dict | None:
    """The object opened at ``payload[start]`` up to the key at ``end``, closed early; ``None`` if malformed."""
    head = payload[start:end].rstrip().rstrip(b",") + b"}"
    try:
        value = json.loads(head)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _added_tokens(header: dict) -> list[tuple[bytes, int]] | None:
    tokens = header.get("added_tokens") or []
    if not all(
        isinstance(t, dict) and isinstance(t.get("content"), str) and isinstance(t.get("id"), int) for t in tokens
    ):
        return None
    if any(t.get(flag) for t in tokens for flag in _ADDED_TOKEN_FLAGS):
        return None
    return [(t["content"].encode(), t["id"]) for t in tokens]


class ByteLevelBPE:
    """A loaded tokenizer.json: ``encode``, ``encode_batch`` and ``vocab_size`` as Gigatoken's tokenizer has them."""

    def __init__(self, library: ctypes.CDLL, handle: int, vocab_size: int) -> None:
        self._library = library
        self._handle = handle
        self.vocab_size = vocab_size
        self._threads = available_cpu_count()

    def __del__(self) -> None:
        self._library.bpe_free(self._handle)

    def encode(self, text: str) -> np.ndarray:
        data = np.frombuffer(text.encode(), dtype=np.uint8)
        tokens, _ = self._encode(data, np.array([0, len(data)], dtype=np.int64), 1)
        return tokens

    def encode_batch(self, texts: ak.Array | list[str], parallel: bool | None = None) -> ak.Array:
        """Token ids per document as an awkward ``var * uint32`` array; ``parallel=False`` runs on one thread."""
        if isinstance(texts, list):
            texts = ak.from_arrow(pa.array(texts, type=pa.large_string()))
        layout = ak.to_layout(texts)
        if not isinstance(layout, ak.contents.ListOffsetArray) or layout.parameter("__array__") != "string":
            raise TypeError(f"ByteLevelBPE.encode_batch takes non-null strings, not {texts.type}.")
        offsets = np.asarray(layout.offsets.data, dtype=np.int64)
        tokens, counts = self._encode(
            np.asarray(layout.content.data), offsets, 1 if parallel is False else self._threads
        )
        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(counts), ak.contents.NumpyArray(tokens)))

    def _encode(self, data: np.ndarray, offsets: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray]:
        count = len(offsets) - 1
        result = self._library.bpe_encode(self._handle, data.ctypes.data, offsets.ctypes.data, count, threads)
        try:
            tokens = np.empty(self._library.bpe_result_total(result), dtype=np.uint32)
            counts = np.empty(count + 1, dtype=np.int64)
            self._library.bpe_result_copy(result, tokens.ctypes.data, counts.ctypes.data)
        finally:
            self._library.bpe_result_free(result)
        return tokens, counts


def load_byte_level_bpe(payload: bytes) -> ByteLevelBPE | None:
    """The tokenizer.json ``payload`` as a ``ByteLevelBPE``, or ``None`` when the encoder is off or does not cover the
    file (another split regex, a normalizer, merges or added tokens it cannot reproduce)."""
    library = _library()
    model = _MODEL_KEY.search(payload)
    if library is None or model is None:
        return None
    vocab = _VOCAB_KEY.search(payload, model.end())
    merges = _MERGES_KEY.search(payload, vocab.end()) if vocab else None
    header = _json_prefix(payload, 0, model.start())
    head = _json_prefix(payload, model.end() - 1, vocab.start()) if vocab else None
    if merges is None or header is None or head is None:
        return None
    added = _added_tokens(header)
    if (
        added is None
        or header.get("normalizer") is not None
        or header.get("pre_tokenizer") != _PRE_TOKENIZER
        or (header.get("post_processor") or {"type": "ByteLevel"}).get("type") != "ByteLevel"
        or {key: head.get(key) for key in _MODEL_HEAD} != _MODEL_HEAD
        or head.keys() - {*_MODEL_HEAD, "ignore_merges"}
    ):
        return None
    special_data = np.frombuffer(b"".join(content for content, _ in added) or b"\0", dtype=np.uint8)
    special_offsets = np.cumsum([0, *(len(content) for content, _ in added)], dtype=np.int64)
    special_ids = np.array([token_id for _, token_id in added], dtype=np.int32)
    base = ctypes.cast(ctypes.c_char_p(payload), ctypes.c_void_p).value
    handle = library.bpe_load(
        base + vocab.end() - 1,
        base + merges.end() - 1,
        int(bool(head.get("ignore_merges"))),
        special_data.ctypes.data,
        special_offsets.ctypes.data,
        special_ids.ctypes.data,
        len(added),
    )
    vocab_entries = library.bpe_stat(handle, 0)
    tokenizer = ByteLevelBPE(library, handle, max(vocab_entries, int(special_ids.max(initial=-1)) + 1))
    # Merges outside the vocabulary, non-byte-level entries and unmapped bytes would all need Gigatoken's rules.
    if library.bpe_stat(handle, 2) or library.bpe_stat(handle, 3) or library.bpe_stat(handle, 5):
        return None
    return tokenizer
