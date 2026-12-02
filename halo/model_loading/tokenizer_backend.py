"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from transformers.utils import is_mistral_common_available

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import awkward as ak
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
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


def _encode_gigatoken_documents(
    native: Any,
    texts: list[str] | pa.Array,
    cap: int | None,
    eos_id: int | None,
    parallel: bool | None,
    keep_empty: bool,
) -> pa.ListArray:
    if isinstance(texts, pa.Array):
        texts = ak.from_arrow(texts.cast(pa.large_string()))
    rows = native.encode_batch(texts, parallel=parallel)
    if eos_id is not None and cap is not None:
        rows = rows[:, :cap]
    if eos_id is not None:
        rows = ak.concatenate([rows, np.full((len(rows), 1), eos_id, dtype=np.uint32)], axis=1)
    elif cap is not None and cap < 0:
        rows = rows[:, :cap]
    arrow = ak.to_arrow(rows, list_to32=True, extensionarray=False)
    if eos_id is None and (cap is not None or not keep_empty):
        lengths = pc.list_value_length(arrow)
        if cap is not None and cap >= 0 and pc.any(pc.greater(lengths, cap)).as_py():
            arrow = (
                pc.list_slice(arrow, 0, cap)
                if cap
                else pa.ListArray.from_arrays(np.zeros(len(arrow) + 1, dtype=np.int32), arrow.values.slice(0, 0))
            )
            lengths = pc.list_value_length(arrow)
        if not keep_empty and pc.any(pc.equal(lengths, 0)).as_py():
            arrow = pc.filter(arrow, pc.greater(lengths, 0))
    int32_max = np.iinfo(np.int32).max
    if (
        pa.types.is_list(arrow.type)
        and arrow.values.type == pa.uint32()
        and native.vocab_size <= int32_max
        and (eos_id is None or 0 <= eos_id <= int32_max)
    ):
        return arrow.view(pa.list_(pa.int32()))
    return arrow.cast(pa.list_(pa.int32()))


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
        return _encode_gigatoken_documents(self.native, texts, cap, eos_id, parallel, keep_empty)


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
    """Build both parsers concurrently from identical bytes; their constructors hold the GIL."""
    script = Path(__file__).with_name("tokenizer_file_reference.py")
    # A seekable input lets the child read the whole snapshot while the native call holds the GIL.
    with tempfile.TemporaryFile() as snapshot, tempfile.TemporaryFile() as output:
        snapshot.write(json.dumps((eos, specials, probes)).encode() + b"\n")
        snapshot.write(payload)
        snapshot.seek(0)
        command = [sys.executable, str(script)]
        with subprocess.Popen(command, stdin=snapshot, stdout=output) as reference:
            native = gigatoken.Tokenizer.from_json(payload)

            def reference_result() -> dict | None:
                status = reference.wait()
                if status:
                    raise subprocess.CalledProcessError(status, command)
                output.seek(0)
                return json.load(output)

            yield native, reference_result


@contextmanager
def open_file_document_tokenizer(
    directory: str, *, verify_before_use: bool = True
) -> Iterator[GigatokenDocumentTokenizer | None]:
    """Verify before use, or on exit when the caller keeps every result staged until then."""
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

    probes = [*_PROBE_TEXTS, " text between ".join(specials[:_MAX_SPECIAL_TOKEN_PROBES])]
    eos = settings.get("eos_token")
    with _load_document_encoders(model_file.read_bytes(), eos, specials, probes) as (native, reference_result):

        def verify() -> dict | None:
            reference = reference_result()
            # These few probes need neither the native batch scheduler nor its separate serial worker cache.
            if reference is not None and [native.encode(text).tolist() for text in probes] != reference["probes"]:
                raise ValueError(
                    f"gigatoken backend diverges from the HF tokenizer ({directory}) on a raw-text probe."
                )
            return reference

        if verify_before_use:
            reference = verify()
            if reference is None:
                yield None
            else:
                yield GigatokenDocumentTokenizer(native, reference["eos_id"], reference["vocabulary"])
            return

        ids = native.encode(eos) if eos is not None else ()
        eos_id = int(ids[0]) if len(ids) == 1 else None
        vocabulary = native.vocab_size

        def verify_staged() -> None:
            reference = verify()
            if reference is None or reference["eos_id"] != eos_id or reference["vocabulary"] != vocabulary:
                raise UnsupportedFileDocumentTokenizer(directory)

        try:
            yield GigatokenDocumentTokenizer(native, eos_id, vocabulary)
        except Exception:
            verify_staged()  # If the direct loader was ineligible, retry even if the unverified bake failed first.
            raise
        else:
            verify_staged()


def load_file_document_tokenizer(directory: str) -> GigatokenDocumentTokenizer | None:
    with open_file_document_tokenizer(directory) as tokenizer:
        return tokenizer


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_native", None)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Encode through Gigatoken with the wrapped HF type for ``isinstance``. Spawned workers rebuild the encoder
    on first use; a fork inherits it."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        # Both interfaces share one encoder; only the wrapped HF tokenizer travels to spawned workers.
        object.__setattr__(self, "_wrapped", tokenizer)
        self._load_encoder()

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            self._load_encoder()
        return self._compat(text, **kwargs)

    def encode_document_ids(
        self,
        texts: list[str] | pa.Array,
        cap: int | None,
        eos_id: int | None,
        *,
        parallel: bool | None = None,
        keep_empty: bool = False,
    ) -> pa.ListArray:
        """Unpadded document IDs in Arrow; keep empty documents when the caller will add EOS."""
        if self._native is None:
            self._load_encoder()
        return _encode_gigatoken_documents(self._native, texts, cap, eos_id, parallel, keep_empty)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_native", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_native", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))

    def _load_encoder(self) -> None:
        self._native = gigatoken.Tokenizer(self._wrapped)
        self._compat = self._native.as_hf()


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
