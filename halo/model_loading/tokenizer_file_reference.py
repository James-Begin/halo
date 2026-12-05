"""Read a tokenizer snapshot with the Hugging Face Tokenizers backend."""

import json
import os
import sys

from tokenizers import Tokenizer
from tokenizers.models import BPE


def _vocabulary_size(reference: Tokenizer) -> int:
    """``reference.get_vocab_size()``, which copies the whole vocabulary to count the model's tokens and the added ones
    together; an added token the model also holds counts once."""
    model = reference.model
    added = {token.content for token in reference.get_added_tokens_decoder().values()}
    return reference.get_vocab_size(with_added_tokens=False) + sum(model.token_to_id(text) is None for text in added)


def main() -> None:
    eos, specials, probes = json.loads(sys.stdin.buffer.readline())
    reference = Tokenizer.from_buffer(sys.stdin.buffer.read())
    added = tuple(reference.get_added_tokens_decoder().values())
    existing = {str(token) for token in added if token.special}
    model = reference.model
    if (
        not existing.issuperset(specials)
        or reference.encode_special_tokens
        or reference.padding is not None
        or any(token.single_word or (token.normalized and reference.normalizer is not None) for token in added)
        or not isinstance(model, BPE)
        or model.dropout
        or model.continuing_subword_prefix
        or model.end_of_word_suffix
    ):
        json.dump(None, sys.stdout)
        return
    reference.no_padding()
    reference.no_truncation()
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
