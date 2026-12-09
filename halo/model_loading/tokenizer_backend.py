"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import awkward as ak
except ImportError:  # the gigatoken extra brings it, for Gigatoken and Halo's C encoder alike
    ak = None
try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def encode_gigatoken_documents(
    native: Any,
    texts: list[str] | pa.Array,
    cap: int | None,
    eos_id: int | None,
    parallel: bool | int | None,
    keep_empty: bool,
) -> pa.ListArray:
    if not len(texts):
        return pa.array([], type=pa.list_(pa.int32()))
    if isinstance(texts, pa.Array):
        casted = texts.cast(pa.large_string())
        if casted.null_count == 0 and casted.buffers()[0] is not None:
            # Drop a retained all-valid bitmap (e.g. after pc.filter) so awkward yields a non-optional string layout.
            casted = pa.Array.from_buffers(
                pa.large_string(), len(casted), [None, *casted.buffers()[1:]], offset=casted.offset
            )
        texts = ak.from_arrow(casted)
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


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_native", None)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` and ``encode_document_ids`` reach Rust;
    ``__class__`` reports the wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and
    rebuilt lazily in map workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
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
        return encode_gigatoken_documents(self._native, texts, cap, eos_id, parallel, keep_empty)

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
    probes = list(PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:MAX_SPECIAL_TOKEN_PROBES]))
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
