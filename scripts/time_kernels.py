"""Time the kernels by the protocol of docs/model.md. Run it only with the machine's lock held."""

import argparse
import itertools
import json
import platform
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from measure_bandwidth import card_state, command, timed  # noqa: E402

from quantized_decode_kernels.cost import BATCHES, SHAPES, bytes_moved, copies_to_time  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

# A call on a matrix of 8 rows and 128 columns moves almost nothing. Its time is the cost of a call.
SMALLEST = (8, 128)
SETTLE_SECONDS = 1.0


def refuse_a_changed_tree():
    if command("git", "status", "--porcelain"):
        raise SystemExit("the tree must be clean so the results can name the commit they ran from")


def committed_calibration(path):
    """The calibration record, which must be in the history that the timing runs from."""
    command("git", "ls-files", "--error-unmatch", str(path))
    record = json.loads(path.read_text(encoding="utf-8"))
    command("git", "merge-base", "--is-ancestor", record["protocol_commit"], "HEAD")
    return record, command("git", "log", "-1", "--format=%H", "--", str(path))


def predictions_for(paths, calibration):
    """Every prediction by its case. A gap stops the run before anything is timed."""
    predicted = {
        (p["format"], p["rows"], p["cols"], p["batch"]): p["seconds"]
        for p in calibration["predicted"]
    }
    formats = {path.fmt for path in paths.values()}
    cases = {(fmt, *shape, batch) for fmt in formats for shape in SHAPES for batch in BATCHES}
    if missing := cases - predicted.keys():
        raise SystemExit(f"the calibration record has no prediction for {sorted(missing)}")
    return predicted


def describe_run(record, calibration, calibration_commit):
    """Where the numbers of a run come from, and the card before it."""
    record["commit"] = command("git", "rev-parse", "HEAD")
    record["calibration"] = calibration.name
    record["calibration_commit"] = calibration_commit
    record["torch"] = torch.__version__
    record["cuda"] = torch.version.cuda
    record["triton_windows"] = metadata.version("triton-windows")
    record["windows"] = platform.version()
    record["gpu_query_before"] = card_state()


def layer(rows, cols):
    g = torch.Generator(device="cuda").manual_seed(rows + cols)
    return torch.randn(rows, cols, generator=g, device="cuda") * 0.02


def activations(batch, cols):
    g = torch.Generator(device="cuda").manual_seed(batch * cols)
    return torch.randn(batch, cols, generator=g, device="cuda").to(torch.bfloat16)


def time_path(path, rows, cols, copies, batches):
    """The samples of each batch size. Every call reads the next copy of the weights."""
    stored = path.store(layer(rows, cols))
    sets = [t.unsqueeze(0).repeat(copies, *[1] * t.dim()) for t in stored]
    turn = itertools.cycle([tuple(t[i] for t in sets) for i in range(copies)])
    inputs = [activations(batch, cols) for batch in batches]
    # Triton compiles a kernel in its first call for a batch size, and the card may lower its clocks
    # meanwhile. All of that happens here, and a second of untimed work follows on every path.
    for x in inputs:
        path.call(x, *next(turn))
    until = time.perf_counter() + SETTLE_SECONDS
    while time.perf_counter() < until:
        path.call(inputs[0], *next(turn))
        torch.cuda.synchronize()
    for batch, x in zip(batches, inputs, strict=True):
        yield batch, timed(lambda x=x: path.call(x, *next(turn)))


def time_everything(paths, predicted, record):
    record["smallest_calls"], record["timings"], record["gpu_query_after_shape"] = [], [], []
    for name, path in paths.items():
        ((_, seconds),) = time_path(path, *SMALLEST, 1, [1])
        record["smallest_calls"].append({"path": name, "seconds": seconds})
        for rows, cols in SHAPES:
            shape = {"path": name, "format": path.fmt, "rows": rows, "cols": cols}
            copies = copies_to_time(path.fmt, rows, cols)
            for batch, seconds in time_path(path, rows, cols, copies, BATCHES):
                prediction = predicted[path.fmt, rows, cols, batch]
                record["timings"].append(
                    {
                        **shape,
                        "batch": batch,
                        "copies": copies,
                        "bytes": bytes_moved(path.fmt, rows, cols, batch),
                        "predicted_seconds": prediction,
                        "seconds": seconds,
                        "measured_over_predicted": statistics.median(seconds) / prediction,
                    }
                )
            record["gpu_query_after_shape"].append({**shape, "gpu_query": card_state()})
            torch.cuda.empty_cache()


def main(paths=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path, help="committed file of measure_bandwidth.py")
    parser.add_argument("out", type=Path, help="results file to create, which must not exist")
    arguments = parser.parse_args()
    refuse_a_changed_tree()
    calibration, calibration_commit = committed_calibration(arguments.calibration.resolve())
    if paths is None:
        from quantized_decode_kernels.paths import PATHS as paths
    predicted = predictions_for(paths, calibration)
    with new_results_file(arguments.out.resolve()) as record:
        describe_run(record, arguments.calibration, calibration_commit)
        time_everything(paths, predicted, record)
        torch.cuda.empty_cache()
        record["gpu_query_after"] = card_state()


if __name__ == "__main__":
    main()
