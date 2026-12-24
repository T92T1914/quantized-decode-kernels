"""Time one decode step of the model for every path, by the protocol of docs/model.md.

Run it only with the machine's lock held.
"""

import argparse
import hashlib
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from measure_bandwidth import SAMPLES, WARMUP, card_state  # noqa: E402
from time_kernels import (  # noqa: E402
    committed_calibration,
    describe_run,
    refuse_a_changed_tree,
)

from quantized_decode_kernels.cost import BATCHES  # noqa: E402
from quantized_decode_kernels.decoder import Cache, Decoder  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

# The SHA-256 of the two files that define the model, at the revision in docs/choices.md.
MODEL = {
    "config.json": "33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48",
    "model.safetensors": "1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0",
}
PROMPT = 128
# True for a step that could not meet its prediction with any kernel.
MARK = "launches_exceed_prediction"


def refuse_another_model(folder):
    for name, expected in MODEL.items():
        with open(folder / name, "rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise SystemExit(f"{name} is not the file at the revision in docs/choices.md")


def predictions_for(paths, calibration):
    """Every prediction by its case. A gap stops the run before anything is timed."""
    predicted = {(p["format"], p["batch"]): p for p in calibration.get("predicted_steps", [])}
    cases = {(path.fmt, batch) for path in paths.values() for batch in BATCHES}
    if missing := cases - predicted.keys():
        raise SystemExit(f"the calibration record has no prediction for {sorted(missing)}")
    return predicted


def decoding(decoder, batch):
    """A function that decodes one more token for every row of a batch, after a random prompt."""
    vocabulary, device = len(decoder.embedding), decoder.embedding.device
    g = torch.Generator().manual_seed(batch)
    prompt = torch.randint(vocabulary, (batch, PROMPT), generator=g).to(device)
    cache = Cache(decoder, batch, PROMPT + WARMUP + SAMPLES)
    token = decoder.next_token(prompt, cache)

    def step():
        nonlocal token
        token = decoder.next_token(token, cache)
        return token

    return step


def time_steps(step):
    """For each sample, the seconds until the step was launched and until it was finished."""
    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    launched, finished = [], []
    for _ in range(SAMPLES):
        start = time.perf_counter()
        step()
        launched.append(time.perf_counter() - start)
        torch.cuda.synchronize()
        finished.append(time.perf_counter() - start)
    return launched, finished


def savings(timings, predicted):
    """The median step in 16 bits less that of each other path, beside the predicted difference."""
    baseline = {t["batch"]: t for t in timings if t["format"] == "bf16"}
    rows = []
    for t in timings:
        if t["format"] == "bf16":
            continue
        other = baseline[t["batch"]]
        saved = statistics.median(other["seconds"]) - statistics.median(t["seconds"])
        expected = predicted[t["format"], t["batch"]]["saved_seconds"]
        rows.append(
            {
                "path": t["path"],
                "batch": t["batch"],
                "saved_seconds": saved,
                "predicted_saved_seconds": expected,
                "measured_over_predicted": saved / expected,
                MARK: t[MARK] or other[MARK],
            }
        )
    return rows


def time_everything(paths, folder, predicted, record, device="cuda"):
    record["timings"], record["gpu_query_after_path"] = [], []
    for name, path in paths.items():
        decoder = Decoder(folder, path, device)
        # Triton compiles in the first steps and the card may lower its clocks meanwhile, so every
        # batch size runs once before the first one that counts.
        for batch in BATCHES:
            time_steps(decoding(decoder, batch))
        for batch in BATCHES:
            launched, finished = time_steps(decoding(decoder, batch))
            prediction, step = predicted[path.fmt, batch]["seconds"], statistics.median(finished)
            record["timings"].append(
                {
                    "path": name,
                    "format": path.fmt,
                    "batch": batch,
                    "predicted_seconds": prediction,
                    "launched_seconds": launched,
                    "seconds": finished,
                    "measured_over_predicted": step / prediction,
                    MARK: statistics.median(launched) > prediction,
                    "tokens_per_second": batch / step,
                }
            )
        record["gpu_query_after_path"].append({"path": name, "gpu_query": card_state()})
        del decoder
        torch.cuda.empty_cache()
    record["savings"] = savings(record["timings"], predicted)


def main(paths=None, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="folder with config.json and model.safetensors")
    parser.add_argument("calibration", type=Path, help="committed file of measure_bandwidth.py")
    parser.add_argument("out", type=Path, help="results file to create, which must not exist")
    arguments = parser.parse_args()
    refuse_a_changed_tree()
    refuse_another_model(arguments.model)
    calibration, calibration_commit = committed_calibration(arguments.calibration.resolve())
    if paths is None:
        from quantized_decode_kernels.paths import PATHS as paths
    predicted = predictions_for(paths, calibration)
    with new_results_file(arguments.out.resolve()) as record:
        describe_run(record, arguments.calibration, calibration_commit)
        record["model_sha256"] = MODEL
        record["prompt_tokens"] = PROMPT
        time_everything(paths, arguments.model, predicted, record, device)
        record["gpu_query_after"] = card_state()


if __name__ == "__main__":
    main()
