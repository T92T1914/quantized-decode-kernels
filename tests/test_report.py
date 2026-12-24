"""The rules for a miss, on invented times."""

import itertools

import pytest

from quantized_decode_kernels.cost import BATCHES
from quantized_decode_kernels.report import CALL, UNEXPLAINED, kernel_table, kernel_timings

US = 1e-6
SHAPES = [(2048, 8192), (8192, 2048)]
# Every prediction is 20 us, of which 10 us are the floor.
CALIBRATION = {
    "launch_floor_seconds": 10 * US,
    "predicted": [
        {"format": fmt, "rows": rows, "cols": cols, "batch": batch, "seconds": 20 * US}
        for fmt, (rows, cols), batch in itertools.product(("int4", "bf16"), SHAPES, BATCHES)
    ],
}
# With its own call the slow path would take 40 us, and the quick one 15 us.
CALLS = {"slow": 30, "quick": 5}
FORMATS = {"slow": "int4", "quick": "bf16"}


def samples(microseconds):
    """Five samples out of order. Their median is neither the first, the second nor the last."""
    return [900 * US, 0.0, microseconds * US, 1 * US, 901 * US]


def timing(path, shape, batch, microseconds):
    case = {"path": path, "format": FORMATS[path], "rows": shape[0], "cols": shape[1]}
    seconds = samples(microseconds)
    return {**case, "batch": batch, "seconds": seconds, "predicted_seconds": 20 * US}


def record(*timings):
    calls = [{"path": path, "seconds": samples(call)} for path, call in CALLS.items()]
    return {"smallest_calls": calls, "timings": list(timings)}


@pytest.mark.parametrize(
    "path, microseconds, reason",
    [
        ("slow", 15.1, None),
        ("slow", 24.9, None),
        ("slow", 25.1, UNEXPLAINED),
        ("slow", 29.9, UNEXPLAINED),
        ("slow", 30.1, CALL),
        ("slow", 49.9, CALL),
        ("slow", 50.1, UNEXPLAINED),
        ("slow", 14.9, UNEXPLAINED),
        ("quick", 14.9, CALL),
        ("quick", 11.1, UNEXPLAINED),
        ("quick", 30.1, UNEXPLAINED),
    ],
)
def test_a_miss_is_explained_only_by_the_cost_of_its_own_call(path, microseconds, reason):
    (row,) = kernel_timings(record(timing(path, SHAPES[0], 1, microseconds)), CALIBRATION)
    assert (row["measured"], row["predicted"]) == (microseconds * US, 20 * US)
    assert (row["smallest_call"], row["reason"]) == (CALLS[path] * US, reason)


def test_the_table_holds_every_case_in_its_place():
    times = {1: 20, 2: 23, 4: 40, 8: 60, 16: 13}
    shuffled = [16, 2, 8, 1, 4]
    timings = [
        timing(path, shape, batch, times[batch] + SHAPES.index(shape))
        for path, shape, batch in itertools.product(CALLS, SHAPES, shuffled)
    ]
    assert kernel_table(kernel_timings(record(*timings), CALIBRATION)).splitlines() == [
        "| Path | Rows by columns | Smallest call | "
        "Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |",
        "|---|---|---|---|---|---|---|---|",
        "| `slow` | 2048 by 8192 | 30.0 | "
        "20.0 (1.00) | 23.0 (1.15) | 40.0 (2.00 c) | 60.0 (3.00 n) | 13.0 (0.65 n) |",
        "| `slow` | 8192 by 2048 | 30.0 | "
        "21.0 (1.05) | 24.0 (1.20) | 41.0 (2.05 c) | 61.0 (3.05 n) | 14.0 (0.70 n) |",
        "| `quick` | 2048 by 8192 | 5.0 | "
        "20.0 (1.00) | 23.0 (1.15) | 40.0 (2.00 n) | 60.0 (3.00 n) | 13.0 (0.65 c) |",
        "| `quick` | 8192 by 2048 | 5.0 | "
        "21.0 (1.05) | 24.0 (1.20) | 41.0 (2.05 n) | 61.0 (3.05 n) | 14.0 (0.70 c) |",
    ]


def test_a_record_of_another_calibration_is_refused():
    other = timing("slow", SHAPES[0], 1, 20)
    other["predicted_seconds"] = 21 * US
    with pytest.raises(ValueError, match="not those of this calibration"):
        kernel_timings(record(other), CALIBRATION)
