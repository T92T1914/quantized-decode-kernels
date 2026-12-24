"""Perplexity of the model on the evaluation text of docs/choices.md, for each compared path.

The files come from scripts/fetch_sources.py. docs/perplexity.md says what is scored.
"""

import argparse
import sys
from importlib import metadata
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


def read_tokens(tokenizer_file, text_file):
    """The rows of the text column, joined as they are, as one sequence of tokens."""
    rows = pq.read_table(text_file, columns=["text"]).column("text").to_pylist()
    encoding = Tokenizer.from_file(str(tokenizer_file)).encode(
        "".join(rows), add_special_tokens=False
    )
    return torch.tensor(encoding.ids)


def main(paths=None, device="cuda", load=Decoder, packages=(), description=__doc__):
    """`load` turns the model folder, an entry of `paths` and the device into what is scored."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model", type=Path, help="folder with the model and its tokenizer")
    parser.add_argument("text", type=Path, help="folder with the parquet file of the text")
    parser.add_argument("out", type=Path, help="results file to create, which must not exist")
    parser.add_argument(
        "--path",
        action="append",
        metavar="NAME",
        help='path to score, named as in docs/perplexity.md, such as "int4 CUDA". It can be given '
        "more than once, and without it every path is scored",
    )
    arguments = parser.parse_args()
    refuse_a_changed_tree()
    pins.refuse_other_files(arguments.model, pins.MODEL | pins.TOKENIZER)
    pins.refuse_other_files(arguments.text, pins.TEXT)
    if paths is None:
        from quantized_decode_kernels.paths import PATHS as paths
    names = arguments.path or list(paths)
    if unknown := [name for name in names if name not in paths]:
        parser.error(f"no path is named {unknown}. The names are {list(paths)}")
    tokens = read_tokens(arguments.model / "tokenizer.json", arguments.text / pins.TEXT_FILE)
    with new_results_file(arguments.out.resolve()) as record:
        record["commit"] = command("git", "rev-parse", "HEAD")
        record["torch"] = torch.__version__
        record["cuda"] = torch.version.cuda
        record |= {package: metadata.version(package) for package in packages}
        record["sha256"] = pins.MODEL | pins.TOKENIZER | pins.TEXT
        record["tokens"] = len(tokens)
        record["window"] = perplexity.WINDOW
        if device == "cuda":
            record["triton_windows"] = metadata.version("triton-windows")
            record["gpu_query_before"] = card_state()
        record["scores"] = []
        for name in names:
            decoder = load(arguments.model, paths[name], device)
            result = perplexity.score(decoder, tokens.to(device), perplexity.WINDOW)
            record["scores"].append({"path": name, "format": paths[name].fmt, **result})
            print(f"{name}: perplexity {result['perplexity']:.4f}", flush=True)
            # The next model is loaded after this one has left the card.
            del decoder
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
