"""Time whole calls with cached weights and the kernels in them, by the protocol of docs/model.md.

Run it only with the machine's lock held.
"""

import argparse
import statistics
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import time_kernels  # noqa: E402
from measure_bandwidth import card_state  # noqa: E402
from time_parts import call_times, prepared_calls, settled_call_times  # noqa: E402

from quantized_decode_kernels.banks import COUNTED, read_seconds  # noqa: E402
from quantized_decode_kernels.cost import BATCHES, SHAPES, copies_to_time  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

PROFILED = 1000  # calls that the profiler watches
WINDOW = 100  # calls that give one median
SAMPLES = 50  # the last calls, which count
NARROW = 128  # columns of a matrix with as many rows as a layer and almost no work in a row
NARROW_BATCHES = (1, 16)


def seconds_per_call(events, calls):
    """The kernels of one call and the seconds that the card spent in them in each call."""
    kernels = [e for e in events if e.activity_type == "kernel"]
    kernels.sort(key=lambda e: e.time_range.start)
    size = len(kernels) // calls
    each = [kernels[i * size : (i + 1) * size] for i in range(calls)]
    names = [k.name for k in each[0]]
    if not size or size * calls != len(kernels) or any([k.name for k in c] != names for c in each):
        raise SystemExit(f"the profiler saw {len(kernels)} kernels in {calls} equal calls")
    seconds = [sum(k.time_range.elapsed_us() for k in call) / 1e6 for call in each]
    return names, seconds


def kernel_times(call):
    """The time of the kernels alone in the last calls, and the medians of all windows of calls.

    CUPTI adds code to every block of a kernel to take its time. The card may lower its clocks while
    the profiler starts, so most calls come before those that count.
    """
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        for _ in range(PROFILED):
            call()
            torch.cuda.synchronize()
    names, seconds = seconds_per_call(profiler.events(), PROFILED)
    windows = [seconds[i : i + WINDOW] for i in range(0, PROFILED, WINDOW)]
    return {
        "kernels": names,
        "kernel_seconds": seconds[-SAMPLES:],
        "kernel_window_medians": [statistics.median(w) for w in windows],
    }


def every_call(paths, record, timed, smallest, timing):
    """Hands each call to a timing and puts what it returns into the case's place in the record."""
    for name, path in paths.items():
        (call,) = prepared_calls(path, *time_kernels.SMALLEST, 1, [1])
        record["smallest_calls"].setdefault(name, {"path": name}).update(smallest(call))
        for rows in sorted({rows for rows, _ in SHAPES}):
            calls = prepared_calls(path, rows, NARROW, 1, NARROW_BATCHES)
            for batch, call in zip(NARROW_BATCHES, calls, strict=True):
                case = {"path": name, "rows": rows, "cols": NARROW, "batch": batch}
                key = name, rows, batch
                record["narrow_calls"].setdefault(key, case).update(timing(call))
        for rows, cols in SHAPES:
            shape = {"path": name, "format": path.fmt, "rows": rows, "cols": cols}
            many = copies_to_time(path.fmt, rows, cols)
            for weights, copies in (("device memory", many), ("cache", 1)):
                calls = prepared_calls(path, rows, cols, copies, BATCHES)
                for batch, call in zip(BATCHES, calls, strict=True):
                    case = {**shape, "batch": batch, "weights": weights, "copies": copies}
                    if name in COUNTED:
                        case["read_seconds"] = read_seconds(name, rows, cols, batch)
                    key = name, rows, cols, batch, weights
                    record["calls"].setdefault(key, case).update(timing(call))
                del calls, call
                torch.cuda.empty_cache()
            state = {**shape, "timed": timed, "gpu_query": card_state()}
            record["gpu_query_after_shape"].append(state)


def time_everything(paths, record, profiled):
    kinds = "smallest_calls", "narrow_calls", "calls"
    record.update({kind: {} for kind in kinds}, gpu_query_after_shape=[])
    every_call(paths, record, "whole calls", settled_call_times, call_times)
    # Last, because the profiler may leave something behind that makes a later call slower.
    every_call(paths, record, "kernels", profiled, profiled)
    record.update({kind: list(record[kind].values()) for kind in kinds})


def main(paths=None, profiled=kernel_times):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path, help="committed file of measure_bandwidth.py")
    parser.add_argument("out", type=Path, help="results file to create, which must not exist")
    arguments = parser.parse_args()
    time_kernels.refuse_a_changed_tree()
    calibration, commit = time_kernels.committed_calibration(arguments.calibration.resolve())
    if paths is None:
        from quantized_decode_kernels.paths import PATHS as paths
    with new_results_file(arguments.out.resolve()) as record:
        time_kernels.describe_run(record, arguments.calibration, commit)
        time_everything(paths, record, profiled)
        record["gpu_query_after"] = card_state()


if __name__ == "__main__":
    main()
