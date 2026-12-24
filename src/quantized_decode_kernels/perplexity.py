"""Perplexity of the decoder on one long text. docs/perplexity.md describes what is scored."""

import math

import torch
import torch.nn.functional as F

WINDOW = 1024


def windows(tokens: torch.Tensor, length: int):
    """Consecutive pieces of `length` tokens. A last piece of one token has nothing to predict."""
    for piece in tokens.split(length):
        if len(piece) > 1:
            yield piece


@torch.inference_mode()
def score(decoder, tokens: torch.Tensor, length: int = WINDOW) -> dict:
    """Score every token of each window after its first, given the tokens before it in the window."""
    total, count = 0.0, 0
    for piece in windows(tokens, length):
        hidden = decoder(piece[None, :-1])
        # The output layer runs in the type of the checkpoint and the logarithms in float32.
        logits = decoder.scores(hidden)[0].float()
        total += F.cross_entropy(logits, piece[1:], reduction="sum").item()
        count += len(piece) - 1
    if not count:
        raise ValueError("the text has no token to predict")
    return {
        "predicted_tokens": count,
        "negative_log_likelihood": total,
        "perplexity": math.exp(total / count),
    }
