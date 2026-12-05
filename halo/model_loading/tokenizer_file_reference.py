"""Read a tokenizer snapshot with the Hugging Face Tokenizers backend."""

import json
import os
import sys

from tokenizers import Tokenizer
from tokenizers.models import BPE

_ADDED_TOKEN_FIELDS = ("content", "single_word", "lstrip", "rstrip", "normalized", "special")
# How Transformers adds every named special token again, replacing the file's flags.
_SPECIAL_TOKEN = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}


def _vocabulary_size(reference: Tokenizer) -> int:
    """``reference.get_vocab_size()``, which copies the whole vocabulary to count the model's tokens and the added ones
    together; an added token the model also holds counts once."""
    model = reference.model
    added = {token.content for token in reference.get_added_tokens_decoder().values()}
    return reference.get_vocab_size(with_added_tokens=False) + sum(model.token_to_id(text) is None for text in added)


def main() -> None:
    if not os.read(int(sys.argv[1]), 1):
        return  # the parent's load failed before it wrote the snapshot
    eos, specials, configured, probes = json.loads(sys.stdin.buffer.readline())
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
