"""Time the launches of a decode step on a small random model, by the protocol of docs/model.md.

It times no step of the chosen model. Run it only with the machine's lock held.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from measure_bandwidth import card_state  # noqa: E402
from time_decode import PROMPT, decoding, time_steps  # noqa: E402
from time_kernels import (  # noqa: E402
    committed_calibration,
    describe_run,
    refuse_a_changed_tree,
)

from quantized_decode_kernels.cost import BATCHES, DECODER_LAYERS  # noqa: E402
from quantized_decode_kernels.decoder import ATTENTION, MLP, NORMS, Decoder  # noqa: E402
from quantized_decode_kernels.launches import LAUNCHES  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

# As many layers as the chosen model, so a step makes as many launches. The matrices are so small
# that the card has little to do.
SMALL = {"hidden_size": 256, "intermediate_size": 512, "num_attention_heads": 4}
VOCABULARY = 256
POSITIONS = 512


def write_small_model(folder):
    """A checkpoint in the layout of the chosen model, with random weights in 16 bits."""
    config = {
        **SMALL,
        "model_type": "llama",
        "num_hidden_layers": DECODER_LAYERS,
        "num_key_value_heads": SMALL["num_attention_heads"],
        "max_position_embeddings": POSITIONS,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": True,
        "rope_theta": 130000.0,
        "rms_norm_eps": 1e-5,
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    hidden, inner = SMALL["hidden_size"], SMALL["intermediate_size"]
    gate, up, down = MLP
    shapes = {"embed_tokens": (VOCABULARY, hidden), "norm": (hidden,)}
    for i in range(DECODER_LAYERS):
        shapes |= {f"layers.{i}.{name}": (hidden,) for name in NORMS}
        shapes |= {f"layers.{i}.{name}": (hidden, hidden) for name in ATTENTION}
        shapes |= {f"layers.{i}.{name}": (inner, hidden) for name in (gate, up)}
        shapes[f"layers.{i}.{down}"] = (hidden, inner)
    g = torch.Generator().manual_seed(1)
    tensors = {
        f"model.{name}.weight": (
            torch.ones(shape) if len(shape) == 1 else torch.randn(shape, generator=g) * 0.02
        ).to(torch.bfloat16)
        for name, shape in shapes.items()
    }
    save_file(tensors, folder / "model.safetensors")


def time_everything(paths, ways, launch_nothing, record, device="cuda"):
    """`ways` gives the ways to launch a step of a decoder, each with a function next_token."""
    record["steps"], record["gpu_query_after_path"] = [], []
    with tempfile.TemporaryDirectory() as folder:
        write_small_model(Path(folder))
        decoders = {name: Decoder(Path(folder), path, device) for name, path in paths.items()}
    for name, decoder in decoders.items():
        # Every case runs once before the first one that counts, as in time_decode.py.
        for counts in (False, True):
            for batch in BATCHES:
                for way, launcher in ways(decoder, name).items():
                    launched, finished = time_steps(decoding(decoder, batch, launcher))
                    case = {"path": name, "batch": batch, "way": way}
                    if counts:
                        case |= {"launched_seconds": launched, "finished_seconds": finished}
                        record["steps"].append(case)
        record["gpu_query_after_path"].append({"path": name, "gpu_query": card_state()})
    for _ in range(2):
        launched, finished = time_steps(launch_nothing)
    record["empty_launches"] = {
        "launches": LAUNCHES,
        "launched_seconds": launched,
        "finished_seconds": finished,
    }


def main(paths=None, ways=None, launch_nothing=None, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path, help="committed file of measure_bandwidth.py")
    parser.add_argument("out", type=Path, help="results file to create, which must not exist")
    arguments = parser.parse_args()
    refuse_a_changed_tree()
    _, calibration_commit = committed_calibration(arguments.calibration.resolve())
    if paths is None:
        from quantized_decode_kernels.cpp_step import NAMES, CppStep, empty_launches
        from quantized_decode_kernels.paths import PATHS

        paths = {name: PATHS[name] for name in NAMES}

        def ways(decoder, name):
            return {"Python": decoder, "C++": CppStep(decoder, name)}

        def launch_nothing():
            empty_launches(LAUNCHES)

    with new_results_file(arguments.out.resolve()) as record:
        describe_run(record, arguments.calibration, calibration_commit)
        record["model"] = SMALL | {"num_hidden_layers": DECODER_LAYERS, "vocab_size": VOCABULARY}
        record["prompt_tokens"] = PROMPT
        time_everything(paths, ways, launch_nothing, record, device)
        record["gpu_query_after"] = card_state()


if __name__ == "__main__":
    main()
