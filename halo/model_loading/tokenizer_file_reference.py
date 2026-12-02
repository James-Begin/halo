"""Read a tokenizer snapshot with the Hugging Face Tokenizers backend."""

import json
import sys

from tokenizers import Tokenizer
from tokenizers.models import BPE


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
            "vocabulary": reference.get_vocab_size(),
            "probes": [reference.encode(text, add_special_tokens=False).ids for text in probes],
        },
        sys.stdout,
    )


if __name__ == "__main__":
    main()
