"""Perplexity of the 16 bit model on the evaluation text of docs/choices.md.

The files come from scripts/fetch_sources.py. docs/perplexity.md says what is scored.
"""

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from measure_bandwidth import card_state, command  # noqa: E402
from time_kernels import refuse_a_changed_tree  # noqa: E402

from quantized_decode_kernels import perplexity, pins  # noqa: E402
from quantized_decode_kernels.decoder import Decoder  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

BASELINE = "bf16 matmul"


def read_tokens(tokenizer_file, text_file):
    """The rows of the text column, joined as they are, as one sequence of tokens."""
    rows = pq.read_table(text_file, columns=["text"]).column("text").to_pylist()
    encoding = Tokenizer.from_file(str(tokenizer_file)).encode(
        "".join(rows), add_special_tokens=False
    )
    return torch.tensor(encoding.ids)


def main(paths=None, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="folder with the model and its tokenizer")
    parser.add_argument("text", type=Path, help="folder with the parquet file of the text")
    parser.add_argument("out", type=Path, help="results file to create, which must not exist")
    arguments = parser.parse_args()
    refuse_a_changed_tree()
    pins.refuse_other_files(arguments.model, pins.MODEL | pins.TOKENIZER)
    pins.refuse_other_files(arguments.text, pins.TEXT)
    if paths is None:
        from quantized_decode_kernels.paths import PATHS as paths
    tokens = read_tokens(arguments.model / "tokenizer.json", arguments.text / pins.TEXT_FILE)
    with new_results_file(arguments.out.resolve()) as record:
        record["commit"] = command("git", "rev-parse", "HEAD")
        record["torch"] = torch.__version__
        record["cuda"] = torch.version.cuda
        record["sha256"] = pins.MODEL | pins.TOKENIZER | pins.TEXT
        record["path"] = BASELINE
        record["tokens"] = len(tokens)
        record["window"] = perplexity.WINDOW
        if device == "cuda":
            record["gpu_query_before"] = card_state()
        decoder = Decoder(arguments.model, paths[BASELINE], device)
        record.update(perplexity.score(decoder, tokens.to(device), perplexity.WINDOW))
        print(f"perplexity {record['perplexity']:.4f} on {record['predicted_tokens']} tokens")


if __name__ == "__main__":
    main()
