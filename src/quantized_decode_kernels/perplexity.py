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


def table(record: dict) -> str:
    """The perplexity of every path of a record and its rise over 16 bits, as Markdown."""
    baseline = next(s["perplexity"] for s in record["scores"] if s["format"] == "bf16")
    lines = ["| Path | Weights | Perplexity | Rise over 16 bits |", "|---|---|---|---|"]
    for s in record["scores"]:
        percent = 100 * (s["perplexity"] / baseline - 1)
        rise = "" if s["format"] == "bf16" else f"{percent:.2f} percent"
        lines.append(f"| `{s['path']}` | `{s['format']}` | {s['perplexity']:.4f} | {rise} |")
    return "\n".join(lines)


def comparison_table(recorded: dict, earlier: dict, compared: dict) -> str:
    """The 4 bit scores of the records beside the 16 bit score of the code that ran each.

    `earlier` holds the paths with the rule of minimum and maximum. Its 16 bit score has to be that
    of `recorded`, because both rows of the decoder are set beside one number.
    """
    scores, before = (
        {s["path"]: s["perplexity"] for r in records for s in r["scores"]}
        for records in ((recorded, compared), (earlier,))
    )
    if scores["bf16 matmul"] != before["bf16 matmul"]:
        raise ValueError("the two runs of the decoder differ in 16 bits")
    scores["int4 min max"] = before["int4 CUDA"]
    lines = ["| Weights | Perplexity | In 16 bits | Rise |", "|---|---|---|---|"]
    for name, baseline in [
        ("int4 CUDA", "bf16 matmul"),
        ("int4 min max", "bf16 matmul"),
        ("int4 float32 scale", "bf16 matmul"),
        ("int4 searched range", "bf16 matmul"),
        ("int4 torchao", "bf16 transformers"),
        ("int4 torchao HQQ", "bf16 transformers"),
    ]:
        rise = 100 * (scores[name] / scores[baseline] - 1)
        cells = f"{scores[name]:.4f} | {scores[baseline]:.4f} | {rise:.2f} percent"
        lines.append(f"| `{name}` | {cells} |")
    return "\n".join(lines)
