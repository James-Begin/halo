"""A native encoder built straight from a model's ``tokenizer.json`` for raw-document bakes (Halo's byte-level BPE where
it covers the file, else Gigatoken), verified against the tokenizer the Transformers loader would build
(``tokenizer_file_reference.py``, in a child process)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType
from typing import Any

import pyarrow as pa
from transformers.models.auto.tokenization_auto import tokenizer_class_from_name
from transformers.tokenization_utils_tokenizers import TokenizersBackend
from transformers.utils import is_mistral_common_available

from halo.model_loading.byte_level_bpe import load_byte_level_bpe
from halo.model_loading.tokenizer_backend import MAX_SPECIAL_TOKEN_PROBES, PROBE_TEXTS, encode_gigatoken_documents

try:
    import gigatoken
except ImportError:
    gigatoken = None

# Transformers 5 loads both as ``TokenizersBackend``, straight from ``tokenizer.json``.
_FILE_TOKENIZER_CLASSES = frozenset({"TokenizersBackend", "PreTrainedTokenizerFast"})
_NAMED_SPECIAL_FIELDS = frozenset(
    {"bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"}
)
# Configuration that leaves what that class encodes without special tokens as the file has it: the post-processor
# (add_bos_token, add_eos_token), decoding and metadata. The reference checks the file already registers the
# added_tokens_decoder that Transformers adds again.
_FILE_TOKENIZER_FIELDS = _NAMED_SPECIAL_FIELDS | {
    "backend",
    "tokenizer_class",
    "extra_special_tokens",
    "added_tokens_decoder",
    "add_bos_token",
    "add_eos_token",
    "clean_up_tokenization_spaces",
    "model_input_names",
    "model_max_length",
    "processor_class",
    "chat_template",
    "response_template",
    "response_schema",
    "padding_side",
    "errors",
    "additional_special_tokens",
}
# Configuration that changes the encoding unless false.
_FALSE_FILE_TOKENIZER_FIELDS = frozenset({"add_prefix_space", "fix_mistral_regex", "split_special_tokens"})


@dataclass(frozen=True)
class GigatokenDocumentTokenizer:
    """A verified tokenizer.json backend for unpadded raw documents."""

    native: Any
    eos_token_id: int | None
    size: int

    def __len__(self) -> int:
        return self.size

    def encode_document_ids(
        self,
        texts: list[str] | pa.Array,
        cap: int | None,
        eos_id: int | None,
        *,
        parallel: bool | int | None = None,
        keep_empty: bool = False,
    ) -> pa.ListArray:
        return encode_gigatoken_documents(self.native, texts, cap, eos_id, parallel, keep_empty)


def _model_specific_specials(settings: dict) -> dict[str, str]:
    """Custom ``*_token`` keys, which Transformers adds again as specials like the named ones."""
    return {
        key: value
        for key, value in settings.items()
        if key.endswith("_token") and key not in _NAMED_SPECIAL_FIELDS and isinstance(value, str)
    }


def _file_specials(settings: dict) -> list[str] | None:
    """Resolve plain named, extra and model-specific specials; AddedToken overrides require the full Transformers
    loader."""
    named = [settings.get(key) for key in sorted(_NAMED_SPECIAL_FIELDS)]
    extra = settings.get("extra_special_tokens") or settings.get("additional_special_tokens") or []
    extra = list(extra.values()) if isinstance(extra, dict) else extra  # a dict names model-specific specials
    if not isinstance(extra, list) or not all(isinstance(value, (str, type(None))) for value in (*named, *extra)):
        return None
    model_specific = _model_specific_specials(settings).values()
    return list(dict.fromkeys(value for value in (*named, *extra, *model_specific) if value))


def _rebuilt_pipeline(settings: dict) -> str | None:
    """The Tokenizers JSON of the pipeline a ``TokenizersBackend`` subclass builds in its constructor, on a stand-in
    vocabulary; ``None`` for a class that overrides anything else or names a special token the config does not."""
    cls = tokenizer_class_from_name(settings["tokenizer_class"])
    methods = (FunctionType, property, classmethod, staticmethod)
    overrides = {key for key, value in vars(cls or object).items() if isinstance(value, methods)}
    if cls is None or cls.__bases__ != (TokenizersBackend,) or overrides != {"__init__"}:
        return None
    try:
        tokenizer = cls(**{key: value for key, value in settings.items() if key != "added_tokens_decoder"})
    except (TypeError, ValueError):  # a constructor that needs more than the config: the Transformers loader builds it
        return None
    # A constructor default the config leaves out (Qwen2Tokenizer's eos_token) is a special the file never names.
    if any(getattr(tokenizer, key) != settings.get(key) for key in _NAMED_SPECIAL_FIELDS):
        return None
    return tokenizer.backend_tokenizer.to_str()


class UnsupportedFileDocumentTokenizer(ValueError):
    """The direct loader cannot reproduce the Transformers tokenizer configuration."""


@contextmanager
def _load_document_encoders(
    payload: bytes,
    eos: str | None,
    specials: list[str],
    added: dict,
    probes: list[str],
    rebuilt: str | None,
    *,
    allow_gigatoken: bool = True,
) -> Iterator[tuple[Any, Callable[[], dict | None] | None]]:
    """Build the native encoder and, in a child process, the Hugging Face reference that checks it. Gigatoken's
    constructor holds the GIL, so the child starts first; Halo's encoder loads first and hands the child the file
    trimmed to the merges the probes can use."""
    script = Path(__file__).with_name("tokenizer_file_reference.py")
    native = load_byte_level_bpe(payload)
    if native is None and (not allow_gigatoken or gigatoken is None):
        yield None, None
        return
    # A seekable input lets the child read the whole snapshot while the native call holds the GIL.
    with tempfile.TemporaryFile() as snapshot, tempfile.TemporaryFile() as output:
        snapshot.write(json.dumps((eos, specials, added, probes, rebuilt)).encode() + b"\n")
        snapshot.write(native.reference_payload(payload, [*probes, eos or ""]) if native is not None else payload)
        snapshot.seek(0)
        command = [sys.executable, str(script)]
        with subprocess.Popen(command, stdin=snapshot, stdout=output) as reference:
            native = native or gigatoken.Tokenizer.from_json(payload)

            def reference_result() -> dict | None:
                status = reference.wait()
                if status:
                    raise subprocess.CalledProcessError(status, command)
                output.seek(0)
                return json.load(output)

            yield native, reference_result


def find_raw_document_encoder(tokenizer: Any) -> GigatokenDocumentTokenizer | None:
    """Build Halo's byte-level BPE from an already-loaded fast tokenizer for raw-document encoding, verified on the
    probe set against ``tokenizer``, or ``None`` when the C encoder does not cover it."""
    if isinstance(tokenizer, GigatokenDocumentTokenizer):
        return tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or backend.encode_special_tokens or getattr(tokenizer, "split_special_tokens", False):
        return None
    native = load_byte_level_bpe(backend.to_str().encode())
    if native is None:
        return None
    specials = [token for token in getattr(tokenizer, "all_special_tokens", ()) if isinstance(token, str)]
    probes = [*PROBE_TEXTS, " text between ".join(specials[:MAX_SPECIAL_TOKEN_PROBES])]
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in probes]
    if [native.encode(text).tolist() for text in probes] != expected:
        raise ValueError(
            f"byte-level BPE backend diverges from the HF tokenizer ({tokenizer.name_or_path}) on a raw-text probe."
        )
    return GigatokenDocumentTokenizer(native, tokenizer.eos_token_id, len(tokenizer))


@contextmanager
def open_file_document_tokenizer(
    directory: str, *, allow_gigatoken: bool = True
) -> Iterator[GigatokenDocumentTokenizer | None]:
    """Build Halo's verified C BPE (or Gigatoken when ``allow_gigatoken`` is True) straight from ``tokenizer.json``
    for a plain tokenizer, ``None`` otherwise. Its IDs are checked against Hugging Face Tokenizers on exit, so the
    caller must keep every result staged until then."""
    path = Path(directory)
    model_file = path / "tokenizer.json"
    config_file = path / "tokenizer_config.json"
    if (
        not model_file.is_file()
        or not config_file.is_file()
        # Transformers only considers Tekken when its optional backend is available.
        or (is_mistral_common_available() and (path / "tekken.json").exists())
    ):
        yield None
        return
    settings = json.loads(config_file.read_text(encoding="utf-8"))
    added = settings.get("added_tokens_decoder")
    if (
        # Transformers reads these legacy files only without an added_tokens_decoder.
        (added is None and any((path / name).exists() for name in ("added_tokens.json", "special_tokens_map.json")))
        or not isinstance(settings.get("tokenizer_class"), str)
        or settings.get("backend") not in (None, "tokenizers")
        or settings.keys()
        - _FILE_TOKENIZER_FIELDS
        - _FALSE_FILE_TOKENIZER_FIELDS
        - _model_specific_specials(settings).keys()
        or any(settings.get(key) for key in _FALSE_FILE_TOKENIZER_FIELDS)
        or not isinstance(added, (dict, type(None)))
    ):
        yield None
        return
    specials = _file_specials(settings)
    rebuilt = None if settings["tokenizer_class"] in _FILE_TOKENIZER_CLASSES else _rebuilt_pipeline(settings)
    if specials is None or (rebuilt is None and settings["tokenizer_class"] not in _FILE_TOKENIZER_CLASSES):
        yield None
        return

    probes = [*PROBE_TEXTS, " text between ".join(specials[:MAX_SPECIAL_TOKEN_PROBES])]
    eos = settings.get("eos_token")
    with _load_document_encoders(
        model_file.read_bytes(), eos, specials, added or {}, probes, rebuilt, allow_gigatoken=allow_gigatoken
    ) as (
        native,
        reference_result,
    ):
        if native is None or reference_result is None:
            yield None
            return
        ids = native.encode(eos) if eos is not None else ()
        eos_id = int(ids[0]) if len(ids) == 1 else None
        vocabulary = native.vocab_size

        def verify() -> None:
            reference = reference_result()
            if reference is None or reference["eos_id"] != eos_id or reference["vocabulary"] != vocabulary:
                raise UnsupportedFileDocumentTokenizer(directory)
            # These few probes need neither the native batch scheduler nor its separate serial worker cache.
            if [native.encode(text).tolist() for text in probes] != reference["probes"]:
                raise ValueError(
                    f"gigatoken backend diverges from the HF tokenizer ({directory}) on a raw-text probe."
                )

        try:
            yield GigatokenDocumentTokenizer(native, eos_id, vocabulary)
        except Exception:
            verify()  # If the direct loader was ineligible, retry even if the unverified bake failed first.
            raise
        else:
            verify()
