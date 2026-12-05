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
from typing import Any

import pyarrow as pa
from transformers.utils import is_mistral_common_available

from halo.model_loading.byte_level_bpe import load_byte_level_bpe
from halo.model_loading.tokenizer_backend import MAX_SPECIAL_TOKEN_PROBES, PROBE_TEXTS, encode_gigatoken_documents

try:
    import gigatoken
except ImportError:
    gigatoken = None

# The plain tokenizer.json loader uses only the added specials already carried inside the file.
_FILE_TOKENIZER_FIELDS = frozenset(
    {
        "backend",
        "tokenizer_class",
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
        "extra_special_tokens",
        "model_max_length",
        "processor_class",
        "chat_template",
    }
)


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
        parallel: bool | None = None,
        keep_empty: bool = False,
    ) -> pa.ListArray:
        return encode_gigatoken_documents(self.native, texts, cap, eos_id, parallel, keep_empty)


def _file_specials(settings: dict) -> list[str] | None:
    """Resolve plain named specials; AddedToken overrides require the full Transformers loader."""
    named = [value for key, value in settings.items() if key.endswith("_token") and value is not None]
    extra = settings.get("extra_special_tokens") or []
    if not isinstance(extra, list) or not all(isinstance(value, str) for value in (*named, *extra)):
        return None
    return list(dict.fromkeys((*named, *extra)))


class UnsupportedFileDocumentTokenizer(ValueError):
    """The direct loader cannot reproduce the Transformers tokenizer configuration."""


@contextmanager
def _load_document_encoders(
    payload: bytes, eos: str | None, specials: list[str], probes: list[str]
) -> Iterator[tuple[Any, Callable[[], dict | None]]]:
    """Build the native encoder and, in a child process, the Hugging Face reference that checks it. Gigatoken's
    constructor holds the GIL, so the child starts first; Halo's encoder loads first and hands the child the file
    trimmed to the merges the probes can use."""
    script = Path(__file__).with_name("tokenizer_file_reference.py")
    native = load_byte_level_bpe(payload)
    # A seekable input lets the child read the whole snapshot while the native call holds the GIL.
    with tempfile.TemporaryFile() as snapshot, tempfile.TemporaryFile() as output:
        snapshot.write(json.dumps((eos, specials, probes)).encode() + b"\n")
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


@contextmanager
def open_file_document_tokenizer(directory: str) -> Iterator[GigatokenDocumentTokenizer | None]:
    """Build Gigatoken straight from ``tokenizer.json`` for a plain tokenizer, ``None`` otherwise. Its IDs are checked
    against Hugging Face Tokenizers on exit, so the caller must keep every result staged until then."""
    path = Path(directory)
    model_file = path / "tokenizer.json"
    config_file = path / "tokenizer_config.json"
    if (
        gigatoken is None
        or not model_file.is_file()
        or not config_file.is_file()
        or any((path / name).exists() for name in ("added_tokens.json", "special_tokens_map.json"))
        # Transformers only considers Tekken when its optional backend is available.
        or (is_mistral_common_available() and (path / "tekken.json").exists())
    ):
        yield None
        return
    settings = json.loads(config_file.read_text(encoding="utf-8"))
    if (
        settings.get("tokenizer_class") != "TokenizersBackend"
        or settings.get("backend") not in (None, "tokenizers")
        or settings.keys() - _FILE_TOKENIZER_FIELDS
    ):
        yield None
        return
    specials = _file_specials(settings)
    if specials is None:
        yield None
        return

    probes = [*PROBE_TEXTS, " text between ".join(specials[:MAX_SPECIAL_TOKEN_PROBES])]
    eos = settings.get("eos_token")
    with _load_document_encoders(model_file.read_bytes(), eos, specials, probes) as (native, reference_result):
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
