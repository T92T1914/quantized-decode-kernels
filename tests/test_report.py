"""The rules for a miss, on invented times."""

import pytest

from quantized_decode_kernels.cost import BATCHES
from quantized_decode_kernels.report import CALL, UNEXPLAINED, kernel_table, kernel_timings

FLOOR = 10e-6
CALIBRATION = {"launch_floor_seconds": FLOOR}


def record(measured, predicted, call=30e-6, path="int4 CUDA"):
    """One case whose three samples have the median `measured`, beside a path with free calls."""
    samples = [9.0, measured, 0.0]
    case = {"path": path, "rows": 2048, "cols": 8192, "batch": 1}
    return {
        "smallest_calls": [
            {"path": "another", "seconds": [0.0]},
            {"path": path, "seconds": [9.0, 0.0, call]},
        ],
        "timings": [{**case, "seconds": samples, "predicted_seconds": predicted}],
    }


# The prediction is 20 us, of which 10 us are the floor. With a call of 30 us it would be 40 us.
@pytest.mark.parametrize(
    "microseconds, reason",
    [
        (15.1, None),
        (24.9, None),
        (25.1, UNEXPLAINED),
        (29.9, UNEXPLAINED),
        (30.1, CALL),
        (49.9, CALL),
        (50.1, UNEXPLAINED),
        (14.9, UNEXPLAINED),
    ],
)
def test_a_miss_is_explained_only_by_the_cost_of_its_own_call(microseconds, reason):
    (row,) = kernel_timings(record(microseconds * 1e-6, 20e-6), CALIBRATION)
    assert row["measured"] == microseconds * 1e-6 and row["predicted"] == 20e-6
    assert row["reason"] == reason


def test_the_table_shows_the_time_the_ratio_and_the_mark():
    rows = []
    for batch, microseconds in zip(BATCHES, [20, 24, 40, 60, 5], strict=True):
        (row,) = kernel_timings(record(microseconds * 1e-6, 20e-6), CALIBRATION)
        rows.append({**row, "batch": batch})
    assert kernel_table(rows).splitlines()[2] == (
        "| `int4 CUDA` | 2048 by 8192 | "
        "20.0 (1.00) | 24.0 (1.20) | 40.0 (2.00 c) | 60.0 (3.00 n) | 5.0 (0.25 n) |"
    )
