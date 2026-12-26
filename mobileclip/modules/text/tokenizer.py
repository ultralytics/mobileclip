# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
#

from __future__ import annotations

from clip.simple_tokenizer import SimpleTokenizer
from torch import Tensor, nn


class ClipTokenizer(nn.Module):
    """Wrap the CLIP tokenizer for a MobileCLIP configuration."""

    def __init__(self, cfg, *args, **kwargs):
        """Initialize the CLIP tokenizer."""
        super().__init__()
        self.context_length = cfg["text_cfg"]["context_length"]
        self.tokenizer = SimpleTokenizer()

    def get_vocab_size(self) -> int:
        """Return the tokenizer vocabulary size."""
        return len(self.tokenizer.encoder)

    def get_encodings(self) -> dict[str, int]:
        """Return the tokenizer encoding map."""
        return self.tokenizer.encoder

    def get_eot_token(self) -> int:
        """Return the end-of-text token ID."""
        return self.tokenizer.eot_token_id

    def get_sot_token(self) -> int:
        """Return the start-of-text token ID."""
        return self.tokenizer.sot_token_id

    def forward(self, input_sentence: str, *args, **kwargs) -> Tensor:
        """Tokenize a sentence to the configured context length."""
        # tokenizer returns indices as a string
        tokenized_sentence = self.tokenizer(input_sentence, self.context_length)
        assert tokenized_sentence.shape[-1] == self.context_length, (
            "Tokenized tensor should be exactly `context_length` long."
        )
        return tokenized_sentence
