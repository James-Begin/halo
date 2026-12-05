"""Read a tokenizer snapshot with the Hugging Face Tokenizers backend."""

import json
import os
import sys

from tokenizers import Tokenizer
from tokenizers.models import BPE

_ADDED_TOKEN_FIELDS = ("content", "single_word", "lstrip", "rstrip", "normalized", "special")
# How Transformers adds every named special token again, replacing the file's flags.
_SPECIAL_TOKEN = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
_BPE_FIELDS = (
    "dropout",
    "unk_token",
    "continuing_subword_prefix",
    "end_of_word_suffix",
    "fuse_unk",
    "byte_fallback",
    "ignore_merges",
)


def _ids_settings(component: object) -> object:
    """A pipeline component's serialized settings, without ``trim_offsets``: it moves offsets, never IDs."""

    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if key != "trim_offsets"}
        return [strip(item) for item in value] if isinstance(value, list) else value

    return None if component is None else strip(json.loads(component.__getstate__()))


def _rebuilds_alike(reference: Tokenizer, rebuilt: Tokenizer, registered: dict, configured: dict) -> bool:
    """Whether a class that rebuilds its pipeline from the file's vocabulary and merges encodes as the file does.
    It keeps only the configured and special added tokens, appending each one outside the vocabulary in ID order."""
    model = reference.model
    outside = sorted(index for index, token in registered.items() if model.token_to_id(token["content"]) != index)
    size = reference.get_vocab_size(with_added_tokens=False)
    return (
        type(rebuilt.model) is type(model)
        and all(getattr(rebuilt.model, field) == getattr(model, field) for field in _BPE_FIELDS)
        and _ids_settings(rebuilt.normalizer) == _ids_settings(reference.normalizer)
        and _ids_settings(rebuilt.pre_tokenizer) == _ids_settings(reference.pre_tokenizer)
        and outside == list(range(size, size + len(outside)))
        and all(str(index) in configured for index in outside)
    )


def _vocabulary_size(reference: Tokenizer) -> int:
    """``reference.get_vocab_size()``, which copies the whole vocabulary to count the model's tokens and the added ones
    together; an added token the model also holds counts once."""
    model = reference.model
    added = {token.content for token in reference.get_added_tokens_decoder().values()}
    return reference.get_vocab_size(with_added_tokens=False) + sum(model.token_to_id(text) is None for text in added)


def main() -> None:
    if not os.read(int(sys.argv[1]), 1):
        return  # the parent's load failed before it wrote the snapshot
    eos, specials, configured, probes, rebuilt = json.loads(sys.stdin.buffer.readline())
    reference = Tokenizer.from_buffer(sys.stdin.buffer.read())
    decoder = reference.get_added_tokens_decoder()
    added = tuple(decoder.values())
    registered = {
        index: {field: getattr(token, field) for field in _ADDED_TOKEN_FIELDS} for index, token in decoder.items()
    }
    by_content = {token["content"]: token for token in registered.values()}
    model = reference.model
    if (
        # Transformers adds the configured tokens and named specials again: each must be the file's own already.
        any(
            registered.get(int(index)) != {field: token.get(field) for field in _ADDED_TOKEN_FIELDS}
            for index, token in configured.items()
        )
        or any(by_content.get(special) != {"content": special, **_SPECIAL_TOKEN} for special in specials)
        or reference.encode_special_tokens
        or reference.truncation is not None
        or reference.padding is not None
        or any(token.single_word or (token.normalized and reference.normalizer is not None) for token in added)
        or not isinstance(model, BPE)
        or model.dropout
        or model.continuing_subword_prefix
        or model.end_of_word_suffix
        or (
            rebuilt is not None
            and (
                by_content.keys() - {token["content"] for token in configured.values()} - set(specials)
                or not _rebuilds_alike(reference, Tokenizer.from_str(rebuilt), registered, configured)
            )
        )
    ):
        json.dump(None, sys.stdout)
        return
    json.dump(
        {
            "eos_id": reference.token_to_id(eos) if eos is not None else None,
            "vocabulary": _vocabulary_size(reference),
            "probes": [reference.encode(text, add_special_tokens=False).ids for text in probes],
        },
        sys.stdout,
    )
    sys.stdout.flush()
    os._exit(0)  # the parent waits for this exit: skip freeing the tokenizer and the interpreter's teardown


if __name__ == "__main__":
    main()
