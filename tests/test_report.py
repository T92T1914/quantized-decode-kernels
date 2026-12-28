"""The rules for a miss, on invented times."""

import itertools

import pytest

from quantized_decode_kernels.cost import BATCHES
from quantized_decode_kernels.report import (
    CALL,
    CARD,
    LAUNCHES,
    UNEXPLAINED,
    card_parts,
    card_table,
    explain_with_parts,
    fit_table,
    split_table,
    kernel_table,
    kernel_timings,
    launch_table,
    marks_of_both,
    step_savings,
    step_table,
    step_timings,
    tokens_table,
)

US = 1e-6
MS = 1e-3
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
FORMATS = {"slow": "int4", "middle": "int8", "quick": "bf16"}


def samples(value, unit=US):
    """Five samples out of order. Their median is neither the first, the second nor the last."""
    return [900 * unit, 0.0, value * unit, unit / 10, 901 * unit]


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


# A step is predicted at 10 ms in 4 bits, 14 ms in 8 bits and 18 ms in 16 bits.
STEPS = {"int4": 10, "int8": 14, "bf16": 18}
STEP_CALIBRATION = {
    "predicted_steps": [
        {"format": fmt, "batch": batch, "seconds": time * MS, "saved_seconds": (18 - time) * MS}
        for (fmt, time), batch in itertools.product(STEPS.items(), BATCHES)
    ]
}


def step(path, batch, milliseconds, launched=1):
    fmt = FORMATS[path]
    return {
        "path": path,
        "format": fmt,
        "batch": batch,
        "seconds": samples(milliseconds, MS),
        "launched_seconds": samples(launched, MS),
        "predicted_seconds": STEPS[fmt] * MS,
    }


@pytest.mark.parametrize(
    "milliseconds, launched, reason",
    [
        (7.6, 1, None),
        (12.4, 1, None),
        (12.4, 12, None),
        (7.4, 1, UNEXPLAINED),
        (12.6, 1, UNEXPLAINED),
        (12.6, 10.2, LAUNCHES),
        (30, 24.1, LAUNCHES),
        (30, 23.9, UNEXPLAINED),
    ],
)
def test_a_step_is_explained_only_by_launches_that_took_most_of_it(milliseconds, launched, reason):
    record = {"timings": [step("slow", 2, milliseconds, launched)]}
    (row,) = step_timings(record, STEP_CALIBRATION)
    assert row["measured"] == pytest.approx(milliseconds * MS)
    assert row["launched"] == pytest.approx(launched * MS)
    assert (row["predicted"], row["reason"]) == (10 * MS, reason)


@pytest.mark.parametrize(
    "low, dense, saved, reason",
    [
        ((10, 1), (18, 1), 8, None),
        ((10, 1), (19.9, 1), 9.9, None),
        ((10, 1), (20.1, 1), 10.1, UNEXPLAINED),
        ((26, 1), (18, 1), -8, UNEXPLAINED),
        # Too small, and the step in 4 bits waited, although it is no miss itself.
        ((11, 10.5), (15, 1), 4, LAUNCHES),
        ((11, 9.9), (15, 1), 4, UNEXPLAINED),
        ((20, 11), (24, 1), 4, UNEXPLAINED),
        ((18, 1), (22, 18.5), 4, UNEXPLAINED),
        # Too large, and the step in 16 bits waited.
        ((10, 1), (22, 18.5), 12, LAUNCHES),
        ((10, 1), (22, 17.9), 12, UNEXPLAINED),
        ((11, 10.5), (24, 1), 13, UNEXPLAINED),
        # Both waited.
        ((11, 10.5), (19, 18.5), 8, None),
        ((20, 19), (24, 23), 4, LAUNCHES),
        ((12, 11), (40, 39), 28, LAUNCHES),
    ],
)
def test_a_saving_is_explained_only_by_a_wait_that_could_cause_it(low, dense, saved, reason):
    steps = [step("slow", 4, *low), step("quick", 4, *dense)]
    (row,) = step_savings(step_timings({"timings": steps}, STEP_CALIBRATION), STEP_CALIBRATION)
    assert (row["path"], row["batch"]) == ("slow", 4)
    assert row["measured"] == pytest.approx(saved * MS)
    assert (row["predicted"], row["reason"]) == (8 * MS, reason)


def test_the_tables_of_the_steps_hold_every_case_in_its_place():
    times = {
        "slow": {1: (8, 2), 2: (11, 3), 4: (13, 11), 8: (16, 4), 16: (20, 5)},
        "middle": {1: (14, 1), 2: (15, 1), 4: (16, 1), 8: (36, 1), 16: (28, 1)},
        "quick": {1: (16.4, 1), 2: (19, 1.5), 4: (20.2, 2), 8: (40, 2.5), 16: (32, 27)},
    }
    shuffled = [16, 2, 8, 1, 4]
    timings = [step(path, b, *times[path][b]) for path, b in itertools.product(times, shuffled)]
    steps = step_timings({"timings": timings}, STEP_CALIBRATION)
    head = [
        "| Path | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |",
        "|---|---|---|---|---|---|",
    ]
    assert step_table(steps).splitlines() == [
        *head,
        "| `slow` | 8.00 (0.80) | 11.00 (1.10) | 13.00 (1.30 l) | "
        "16.00 (1.60 n) | 20.00 (2.00 n) |",
        "| `middle` | 14.00 (1.00) | 15.00 (1.07) | 16.00 (1.14) | "
        "36.00 (2.57 n) | 28.00 (2.00 n) |",
        "| `quick` | 16.40 (0.91) | 19.00 (1.06) | 20.20 (1.12) | "
        "40.00 (2.22 n) | 32.00 (1.78 l) |",
    ]
    assert step_table(step_savings(steps, STEP_CALIBRATION)).splitlines() == [
        *head,
        "| `slow` | 8.40 (1.05) | 8.00 (1.00) | 7.20 (0.90) | 24.00 (3.00 n) | 12.00 (1.50 l) |",
        "| `middle` | 2.40 (0.60 n) | 4.00 (1.00) | 4.20 (1.05) | 4.00 (1.00) | 4.00 (1.00) |",
    ]
    assert launch_table(steps).splitlines() == [
        *head,
        "| `slow` | 2.00 | 3.00 | 11.00 | 4.00 | 5.00 |",
        "| `middle` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |",
        "| `quick` | 1.00 | 1.50 | 2.00 | 2.50 | 27.00 |",
    ]
    assert tokens_table(steps).splitlines() == [
        *head,
        "| `slow` | 125 | 182 | 308 | 500 | 800 |",
        "| `middle` | 71 | 133 | 250 | 222 | 571 |",
        "| `quick` | 61 | 105 | 198 | 200 | 500 |",
    ]


def test_steps_of_another_calibration_are_refused():
    other = step("slow", 1, 10)
    other["predicted_seconds"] = 11 * MS
    with pytest.raises(ValueError, match="not those of this calibration"):
        step_timings({"timings": [other]}, STEP_CALIBRATION)


def parts_record(call, memory, cache, batches=(1,), read=None, settled=True):
    """The record of one path, whose smallest call takes 2 us on the card."""
    smallest = {"path": "slow", "finished_seconds": samples(call), "card_seconds": samples(2)}
    smallest["settled"] = settled
    entries = []
    for shape, batch in itertools.product(SHAPES, batches):
        case = {"path": "slow", "format": "int4", "rows": shape[0], "cols": shape[1]}
        for weights, work in (("cache", cache), ("device memory", memory)):
            entry = {**case, "batch": batch, "weights": weights}
            entry["card_seconds"] = samples(work + 2)
            if read is not None:
                entry["read_seconds"] = read * US
            entries.append(entry)
    return {"smallest_calls": [smallest], "card": entries}


def test_the_work_of_a_call_leaves_out_that_of_the_smallest_call():
    (part, _) = card_parts(parts_record(call=30, memory=17, cache=12, read=11))
    assert (part["path"], part["rows"], part["cols"], part["batch"]) == ("slow", *SHAPES[0], 1)
    assert part["smallest_call"] == 30 * US and part["read"] == 11 * US
    assert part["from_memory"] == pytest.approx(17 * US)
    assert part["from_cache"] == pytest.approx(12 * US)
    assert part["reads_explain"]


def test_the_work_can_be_read_from_whole_calls_or_from_the_kernels_alone():
    recorded = parts_record(call=30, memory=17, cache=12)
    recorded["calls"] = recorded.pop("card")
    (smallest,) = recorded["smallest_calls"]
    smallest["kernel_seconds"] = smallest.pop("card_seconds")
    for entry in recorded["calls"]:
        # The kernel takes 1 us more than the call shows beyond its smallest call of 30 us.
        entry["finished_seconds"] = [s + 27 * US for s in entry["card_seconds"]]
        entry["kernel_seconds"] = entry.pop("card_seconds")
    whole = card_parts(recorded, "calls", "finished_seconds")[0]
    alone = card_parts(recorded, "calls", "kernel_seconds")[0]
    assert whole["from_cache"] == pytest.approx(11 * US)
    assert whole["from_memory"] == pytest.approx(16 * US)
    assert alone["from_cache"] == pytest.approx(12 * US)
    assert whole["smallest_call"] == alone["smallest_call"] == 30 * US


@pytest.mark.parametrize(
    "work, explained", [(7.4, False), (7.6, True), (12.4, True), (12.6, False)]
)
def test_the_counted_reads_explain_work_within_a_quarter_of_them(work, explained):
    part = card_parts(parts_record(call=30, memory=17, cache=work, read=10))[0]
    assert part["reads_explain"] is explained
    assert not card_parts(parts_record(call=30, memory=17, cache=work))[0]["reads_explain"]


@pytest.mark.parametrize(
    "microseconds, call, cache, reason",
    [
        # Within 25 percent of the prediction of 20 us, so no miss, whatever the card did.
        (24.9, 30, 200, None),
        # 30 + 50 us, more than the 10 us of reading the bytes.
        (80, 30, 50, CARD),
        (99.9, 30, 50, CARD),
        (100.1, 30, 50, UNEXPLAINED),
        (59.9, 30, 50, UNEXPLAINED),
        # The cost of a call explains 40 us already, whether the work is a little longer or not.
        (40, 30, 9.9, CALL),
        (40, 30, 10.1, CALL),
        # The call has settled at 15 us and no longer explains 40 us, which it did at 30.
        (40, 15, 5, UNEXPLAINED),
        # The card works for 90 us, so 40 us are not the cost of a call and reading.
        (40, 30, 90, UNEXPLAINED),
    ],
)
def test_the_parts_of_a_call_explain_a_miss(microseconds, call, cache, reason):
    rows = kernel_timings(record(timing("slow", SHAPES[0], 1, microseconds)), CALIBRATION)
    parts = card_parts(parts_record(call, memory=300, cache=cache))
    (row,) = explain_with_parts(rows, parts, CALIBRATION)
    assert row["reason"] == reason
    assert row["smallest_call"] == call * US and row["measured"] == rows[0]["measured"]


def test_a_reason_needs_both_readings_of_the_work():
    rows = kernel_timings(record(timing("slow", SHAPES[0], 1, 80)), CALIBRATION)
    # 30 + 50 us explain the timing and 30 + 90 us do not.
    long, short = (
        explain_with_parts(rows, card_parts(parts_record(30, 300, work)), CALIBRATION)
        for work in (90, 50)
    )
    assert marks_of_both(short, short) == short and short[0]["reason"] == CARD
    assert marks_of_both(short, long)[0] == {**short[0], "reason": UNEXPLAINED}
    assert marks_of_both(long, short)[0] == long[0] and long[0]["reason"] == UNEXPLAINED


def test_a_smallest_call_that_never_settled_explains_nothing():
    rows = kernel_timings(record(timing("slow", SHAPES[0], 1, 80)), CALIBRATION)
    for settled, reason in ((True, CARD), (False, UNEXPLAINED)):
        parts = card_parts(parts_record(call=30, memory=300, cache=50, settled=settled))
        assert explain_with_parts(rows, parts, CALIBRATION)[0]["reason"] == reason


def test_the_table_of_a_call_in_parts_sets_their_sum_beside_the_whole():
    recorded = parts_record(call=30, memory=20, cache=10)
    case = {"path": "slow", "rows": SHAPES[0][0], "cols": SHAPES[0][1], "batch": 1}
    recorded["split_calls"] = [
        {**case, "weights": w, "launched_seconds": samples(12), "finished_seconds": samples(50)}
        for w in ("device memory", "cache")
    ]
    lines = split_table(recorded, card_parts(recorded)).splitlines()
    assert lines[0].startswith("| Path | Weights in | Launch | Work on the card | Whole call |")
    assert lines[2:] == [
        "| `slow` | device memory | 12.0 | 20.0 | 50.0 | 50.0 (1.00) |",
        "| `slow` | cache | 12.0 | 10.0 | 50.0 | 40.0 (0.80) |",
    ]


def test_the_table_of_the_work_on_the_card():
    first = {shape: 10 * (i + 1) for i, shape in enumerate(SHAPES)}
    parts = [
        {
            "path": path,
            "rows": shape[0],
            "cols": shape[1],
            "batch": batch,
            "from_cache": (first[shape] + batch) * US,
            "from_memory": 2 * (first[shape] + batch) * US,
            "read": 10 * US if path == "slow" else None,
        }
        for path, shape, batch in itertools.product(("slow", "quick"), SHAPES, (16, 8, 4, 2, 1))
    ]
    lines = card_table(parts, shapes=SHAPES).splitlines()
    assert lines[0] == (
        "| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |"
    )
    assert lines[2] == (
        "| `slow` | 2048 by 8192 | 11.0 (1.10) | 12.0 (1.20) | 14.0 (1.40) | 18.0 (1.80) "
        "| 26.0 (2.60) |"
    )
    assert lines[5] == "| `quick` | 8192 by 2048 | 21.0 | 22.0 | 24.0 | 28.0 | 36.0 |"
    lines = card_table(parts, "from_memory", "from_cache", SHAPES).splitlines()
    assert lines[5].startswith("| `quick` | 8192 by 2048 | 42.0 (2.00) | 44.0 (2.00) |")


def test_a_miss_explained_by_the_card_has_its_own_mark():
    rows = [
        {
            "path": "slow",
            "rows": 2048,
            "cols": 8192,
            "batch": batch,
            "measured": 80 * US,
            "predicted": 20 * US,
            "smallest_call": 30 * US,
            "reason": CARD,
        }
        for batch in BATCHES
    ]
    assert "| 30.0 | 80.0 (4.00 w) |" in kernel_table(rows)


def test_the_table_of_the_fit_sets_a_timing_beside_the_sum_of_its_parts():
    # The parts add up to 30 + 50 us, or to 30 + 10 us where the work is shorter than reading.
    times = {1: 80, 2: 20, 4: 120, 8: 96, 16: 44}
    timings = [timing("slow", s, b, times[b]) for s in reversed(SHAPES) for b in reversed(BATCHES)]
    rows = kernel_timings(record(*timings), CALIBRATION)
    long = explain_with_parts(rows, card_parts(parts_record(30, 300, 50, BATCHES)), CALIBRATION)
    assert [r["from_parts"] for r in long] == [pytest.approx(80 * US)] * len(rows)
    assert fit_table(long, SHAPES).splitlines() == [
        "| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |",
        "|---|---|---|---|---|---|---|",
        "| `slow` | 2048 by 8192 | 1.00 w | 0.25 | 1.50 n | 1.20 w | 0.55 n |",
        "| `slow` | 8192 by 2048 | 1.00 w | 0.25 | 1.50 n | 1.20 w | 0.55 n |",
    ]
    short = explain_with_parts(rows, card_parts(parts_record(30, 300, 5, BATCHES)), CALIBRATION)
    assert [r["from_parts"] for r in short] == [pytest.approx(40 * US)] * len(rows)
    assert fit_table(short, SHAPES).splitlines()[2] == (
        "| `slow` | 2048 by 8192 | 2.00 n | 0.50 | 3.00 n | 2.40 n | 1.10 c |"
    )
