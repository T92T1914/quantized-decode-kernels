"""Time the launch of a call and its work on the card apart, by the protocol of docs/model.md.

Run it only with the machine's lock held.
"""

import argparse
import itertools
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import time_kernels  # noqa: E402
from measure_bandwidth import COPY_BYTES, card_state  # noqa: E402

from quantized_decode_kernels.banks import COUNTED, read_seconds  # noqa: E402
from quantized_decode_kernels.cost import BATCHES, SHAPES, copies_to_time  # noqa: E402
from quantized_decode_kernels.results import new_results_file  # noqa: E402

WINDOW = 200  # calls that give one median
LAST = 10  # windows whose medians have to agree
AGREE = 0.10
SPAN, LONGEST = 5.0, 30.0  # seconds of windows
SAMPLES = 20
CALLS = 20  # between the two events of a sample
HOLD_COPIES = 4  # of 1 GiB, about 10 ms, while 20 calls are launched
SPLIT = (2048, 2048, 1)  # the shape and batch size whose launch is timed as well


def call_times(call):
    """Seconds until each call was launched and until the card had finished it."""
    launched, finished = [], []
    for _ in range(WINDOW):
        start = time.perf_counter()
        call()
        launched.append(time.perf_counter() - start)
        torch.cuda.synchronize()
        finished.append(time.perf_counter() - start)
    return {"launched_seconds": launched, "finished_seconds": finished}


def settled_call_times(call):
    """The last window of calls after 5 seconds, once ten medians in a row agree, and all medians.

    The smallest call of `int4 Triton` has taken twice its later time after a second of calls, so
    two windows that agree are no sign that a call has settled.
    """
    medians = {"launched_seconds": [], "finished_seconds": []}
    start = time.perf_counter()
    while True:
        window = call_times(call)
        for kind, found in medians.items():
            found.append(statistics.median(window[kind]))
        passed = time.perf_counter() - start
        last = medians["finished_seconds"][-LAST:]
        settled = len(last) == LAST and max(last) <= (1 + AGREE) * min(last)
        if (passed >= SPAN and settled) or passed >= LONGEST:
            return {**window, "settled": settled, "window_medians": medians}


def card_times(call, hold, event):
    """Seconds of the card for one call, and the number of samples that were thrown away.

    `hold` keeps the card busy while the calls of a sample are launched, so the card never waits for
    a launch between the two events. A sample whose first event had passed by then is thrown away,
    and the card is held for longer from then on.
    """
    seconds, thrown = [], 0
    while len(seconds) < SAMPLES:
        hold(HOLD_COPIES * (1 + thrown))
        # The copy has pushed the weights out of the cache. Two calls bring a single copy back.
        call()
        call()
        first, last = event(), event()
        first.record()
        for _ in range(CALLS):
            call()
        last.record()
        waited = not first.query()
        last.synchronize()
        if waited:
            seconds.append(first.elapsed_time(last) / 1e3 / CALLS)
        elif (thrown := thrown + 1) > SAMPLES:
            raise SystemExit("the card kept finishing its copy before the calls were launched")
    return {"card_seconds": seconds, "samples_thrown_away": thrown}


def holder():
    source = torch.zeros(COPY_BYTES // 2, dtype=torch.bfloat16, device="cuda")
    target = torch.zeros_like(source)

    def hold(copies):
        for _ in range(copies):
            target.copy_(source)
        # Reading leaves nothing in the cache that the timed calls would have to write back.
        source.sum()

    return hold


def timed_event():
    return torch.cuda.Event(enable_timing=True)


def prepared_calls(path, rows, cols, copies, batches):
    """A call for each batch size. Every call reads the next copy of the weights."""
    stored = path.store(time_kernels.layer(rows, cols))
    sets = [t.unsqueeze(0).repeat(copies, *[1] * t.dim()) for t in stored]
    turn = itertools.cycle([tuple(t[i] for t in sets) for i in range(copies)])
    calls = []
    for batch in batches:
        x = time_kernels.activations(batch, cols)
        calls.append(lambda x=x: path.call(x, *next(turn)))
        calls[-1]()  # Triton compiles a kernel in its first call for a batch size
    until = time.perf_counter() + time_kernels.SETTLE_SECONDS
    while time.perf_counter() < until:
        calls[0]()
        torch.cuda.synchronize()
    return calls


def time_everything(paths, record, hold, event):
    record["smallest_calls"], record["split_calls"], record["card"] = [], [], []
    record["gpu_query_after_shape"] = []
    for name, path in paths.items():
        (call,) = prepared_calls(path, *time_kernels.SMALLEST, 1, [1])
        entry = {"path": name, **settled_call_times(call), **card_times(call, hold, event)}
        record["smallest_calls"].append(entry)
        for rows, cols in SHAPES:
            shape = {"path": name, "format": path.fmt, "rows": rows, "cols": cols}
            many = copies_to_time(path.fmt, rows, cols)
            for weights, copies in (("device memory", many), ("cache", 1)):
                calls = prepared_calls(path, rows, cols, copies, BATCHES)
                for batch, call in zip(BATCHES, calls, strict=True):
                    case = {**shape, "batch": batch, "weights": weights, "copies": copies}
                    if (rows, cols, batch) == SPLIT:
                        record["split_calls"].append({**case, **settled_call_times(call)})
                    timed = card_times(call, hold, event)
                    if name in COUNTED:
                        timed["read_seconds"] = read_seconds(name, rows, cols, batch)
                    record["card"].append({**case, **timed})
                del calls, call
                torch.cuda.empty_cache()
            record["gpu_query_after_shape"].append({**shape, "gpu_query": card_state()})


def main(paths=None, hold=None, event=timed_event):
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
        time_everything(paths, record, hold or holder(), event)
        record["gpu_query_after"] = card_state()


if __name__ == "__main__":
    main()
