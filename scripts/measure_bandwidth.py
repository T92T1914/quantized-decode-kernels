"""The calibration protocol of docs/model.md. Run it only while holding the machine's lock."""

import argparse
import platform
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantized_decode_kernels import cost  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

COPY_BYTES = 2**30
WARMUP = 10
SAMPLES = 50


def timed(operation):
    for _ in range(WARMUP):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(SAMPLES):
        start = time.perf_counter()
        operation()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return samples


def bandwidth_from(copy_seconds, floor):
    """The copy median holds one launch floor, which the model adds back on its own."""
    if copy_seconds <= floor:
        raise ValueError("the copy did not take longer than the launch floor")
    return 2 * COPY_BYTES / (copy_seconds - floor)


def predictions(bandwidth, floor):
    """Seconds for every case of docs/model.md, fixed before any kernel is timed."""
    return [
        {
            "format": fmt,
            "rows": rows,
            "cols": cols,
            "batch": batch,
            "seconds": cost.predict_seconds(
                cost.bytes_moved(fmt, rows, cols, batch), bandwidth, floor
            ),
        }
        for fmt in cost.FORMATS
        for rows, cols in cost.SHAPES
        for batch in cost.BATCHES
    ]


def step_predictions(bandwidth, floor):
    """Seconds for every decode step of docs/model.md, and those saved against 16 bit weights."""
    baseline = {batch: cost.whole_step_bytes("bf16", batch) for batch in cost.BATCHES}
    return [
        {
            "format": fmt,
            "batch": batch,
            "seconds": cost.predict_seconds(moved, bandwidth, floor),
            "saved_seconds": (baseline[batch] - moved) / bandwidth,
        }
        for fmt in cost.FORMATS
        for batch in cost.BATCHES
        for moved in [cost.whole_step_bytes(fmt, batch)]
    ]


def command(*args):
    done = subprocess.run(args, capture_output=True, text=True, check=True, cwd=ROOT)
    return done.stdout.strip()


def card_state():
    query = "driver_version,name,pstate,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw"
    return command("nvidia-smi", f"--query-gpu={query}", "--format=csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", help="results file to create, which must not exist")
    out = Path(parser.parse_args().out).resolve()
    if command("git", "status", "--porcelain"):
        raise SystemExit("the tree must be clean so the results can name the protocol commit")
    load_before = card_state()
    with new_results_file(out) as record:
        source = torch.ones(COPY_BYTES // 2, dtype=torch.bfloat16, device="cuda")
        target = torch.empty_like(source)
        copy = timed(lambda: target.copy_(source))
        one = torch.zeros(1, device="cuda")
        floor = timed(lambda: one.add_(1))
        del source, target, one
        torch.cuda.empty_cache()
        launch = statistics.median(floor)
        bandwidth = bandwidth_from(statistics.median(copy), launch)
        record["protocol_commit"] = command("git", "rev-parse", "HEAD")
        record["copy_bytes_read_and_written"] = 2 * COPY_BYTES
        record["copy_seconds"] = copy
        record["floor_seconds"] = floor
        record["bandwidth_bytes_per_second"] = bandwidth
        record["launch_floor_seconds"] = launch
        record["predicted"] = predictions(bandwidth, launch)
        record["predicted_steps"] = step_predictions(bandwidth, launch)
        record["torch"] = torch.__version__
        record["cuda"] = torch.version.cuda
        record["triton_windows"] = metadata.version("triton-windows")
        record["windows"] = platform.version()
        record["gpu_query_before"] = load_before
        record["gpu_query_after"] = card_state()


if __name__ == "__main__":
    main()
