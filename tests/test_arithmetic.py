"""The term for the arithmetic of the CUDA kernels in docs/model.md."""

import json
import re
import statistics
from pathlib import Path

import pytest

from quantized_decode_kernels.arithmetic import (
    FLOAT_RATE,
    INTEGER_RATE,
    REBUILD,
    arithmetic_seconds,
    call_seconds,
    operations,
    prediction_table,
    table,
)
from quantized_decode_kernels.banks import CLOCK, MULTIPROCESSORS
from quantized_decode_kernels.cost import SHAPES
from quantized_decode_kernels.report import card_parts, is_miss, kernel_timings

ROOT = Path(__file__).resolve().parents[1]
MODEL = (ROOT / "docs" / "model.md").read_text(encoding="utf-8")
LATE = [(fmt, *shape, batch) for fmt in ("int4", "int8") for shape in SHAPES for batch in (8, 16)]


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


@pytest.fixture
def calibration():
    return load("bandwidth-20261224.json")


def test_operations_counted_by_hand():
    # One load of 32 weights in 4 bits. Of every eight weights seven are shifted and seven masked,
    # and all are converted. Each of the 16 vectors has 32 activations to take out of their words.
    assert operations("int4", 1, 32, 16) == {
        "float": 32 + 16 * 32,
        "integer": 4 * (7 + 7) + 32 + 16 * 32,
    }
    # One load of 16 weights in 8 bits. Of every four weights three are shifted.
    assert operations("int8", 1, 16, 16) == {
        "float": 16 + 16 * 16,
        "integer": 4 * 3 + 16 + 16 * 16,
    }
    four, eight = operations("int4", 1, 32, 16), operations("int8", 1, 16, 16)
    assert (
        f"For 32 weights in 4 bits `nvdisasm` shows {four['float']} float and "
        f"{four['integer']:.0f} integer operations, and for 16 weights in 8 bits "
        f"{eight['float']} and {eight['integer']:.0f}."
    ) in MODEL


def test_the_page_gives_the_rates_and_the_operations_of_the_code():
    four, eight = REBUILD["int4"], REBUILD["int8"]
    for said in (
        f"gives at most {FLOAT_RATE} results of a multiplication",
        f"It gives at most {INTEGER_RATE} of a shift",
        f"In 4 bits this takes {four - 1} shifts and masks on average, one conversion",
        f"In 8 bits it takes {eight - 1} shifts, one conversion",
        f"`b + 1` float operations, and `b + {four}` integer operations in 4 bits or `b + {eight}`",
        f"divided by {INTEGER_RATE}, by {MULTIPROCESSORS} multiprocessors and by "
        f"{CLOCK / 1e6:,.0f} MHz",
    ):
        assert said in MODEL, said


def test_the_page_says_what_other_rates_would_change():
    slow = [
        ((b + REBUILD["int8"] - 1) / INTEGER_RATE + 1 / 16) / ((b + REBUILD["int8"]) / INTEGER_RATE)
        for b in (8, 16)
    ]
    assert (
        f"would take {slow[0]:.2f} times as long at batch 8 and {slow[1]:.2f} times at batch 16."
    ) in MODEL
    # Half of the activations are shifted and half are masked, as is half of the 4 bit rebuilding.
    shares = [
        100
        * max((shifts + b / 2) / INTEGER_RATE, (b + 1) / FLOAT_RATE)
        / ((b + REBUILD[fmt]) / INTEGER_RATE)
        for fmt, shifts in (("int4", 7 / 8), ("int8", 3 / 4))
        for b in (8, 16)
    ]
    assert (
        f"would take {min(shares):.0f} to {max(shares):.0f} percent of the time counted here."
    ) in MODEL
    # nvdisasm shows 57, 15 and 2 of IMAD.WIDE, IADD3 and PRMT in the 4 bit loop, 29, 7 and 4 in
    # the 8 bit one.
    more = [
        100 * extra / operations(fmt, 1, weights, 16)["integer"]
        for fmt, weights, extra in (("int4", 32, 57 + 15 + 2), ("int8", 16, 29 + 7 + 4))
    ]
    assert (
        f"would add {more[0]:.0f} percent to the integer operations in 4 bits and {more[1]:.0f} "
        "percent in 8 bits."
    ) in MODEL


def test_the_kernel_takes_two_activations_from_a_word_and_shifts_as_counted():
    code = (ROOT / "csrc" / "kernels.cu").read_text(encoding="utf-8")
    assert "return __uint_as_float(pair << 16);" in code
    assert "return __uint_as_float(pair & 0xffff0000u);" in code
    assert "w[k] = fmaf(s, static_cast<float>((words[i] >> (4 * k)) & 15u), b);" in code
    assert (
        "w[k] = s * static_cast<float>(static_cast<signed char>("
        "words[2 * i + k / 4] >> (8 * (k % 4))));"
    ) in code


def test_the_time_is_that_of_the_integer_units():
    # 8192 rows of 2048 weights at batch 16, with 18.75 integer operations for each weight.
    clocks = 8192 * 2048 * 18.75 / 64 / MULTIPROCESSORS
    assert arithmetic_seconds("int4", 8192, 2048, 16) == pytest.approx(clocks / CLOCK)
    assert table() in MODEL


def test_a_call_takes_the_longest_of_its_parts(calibration):
    floor = calibration["launch_floor_seconds"]
    case = ("int4", 8192, 2048)
    # At batch 1 the bytes take longest, and at batch 16 the arithmetic or the reads.
    (committed,) = [
        p["seconds"]
        for p in calibration["predicted"]
        if (p["format"], p["rows"], p["cols"], p["batch"]) == (*case, 1)
    ]
    assert call_seconds(calibration, *case, 1) == committed
    assert call_seconds(calibration, *case, 16) == floor + arithmetic_seconds(*case, 16)
    assert call_seconds(calibration, *case, 16, reads=True) > call_seconds(calibration, *case, 16)
    assert prediction_table(calibration) in MODEL


def left(measured, calibration, reads):
    """The late cases that are misses against the calls predicted with the term."""
    return [
        case
        for case in LATE
        if is_miss(measured[case], call_seconds(calibration, *case, reads))
    ]


def test_the_page_says_which_misses_the_term_leaves(calibration):
    timings = {
        (r["path"], r["rows"], r["cols"], r["batch"]): r
        for r in kernel_timings(load("kernels-20261224.json"), calibration)
    }
    first = {case: timings[f"{case[0]} CUDA", *case[1:]] for case in LATE}
    bytes_only = {case: r["predicted"] for case, r in first.items()}
    second = {
        (c["format"], c["rows"], c["cols"], c["batch"]): statistics.median(c["finished_seconds"])
        for c in load("cached-20261226.json")["calls"]
        if c["weights"] == "device memory" and c["path"].endswith("CUDA")
    }
    slow = [("int8", *shape, 16) for shape in SHAPES]
    for measured, with_reads, said in (
        (
            {case: r["measured"] for case, r in first.items()},
            [("int8", 2048, 2048, 16), ("int8", 2048, 8192, 16)],
            "all 9 misses stay misses with it. With the reads 2 of the 9 are left, both of `int8 "
            "CUDA` at batch 16.",
        ),
        (
            second,
            [("int4", 2048, 2048, 8), ("int4", 2048, 2048, 16), *slow],
            "The same 9 are misses there, and with the reads 5 are left, the three of `int8 CUDA` "
            "at batch 16 and `int4 CUDA` on 2048 by 2048 at batch 8 and 16.",
        ),
    ):
        misses = [case for case in LATE if is_miss(measured[case], bytes_only[case])]
        assert misses == [("int4", *s, b) for s in SHAPES for b in (8, 16)] + slow
        # No timing that held becomes a miss.
        assert left(measured, calibration, False) == misses
        assert left(measured, calibration, True) == with_reads
        assert said in MODEL
    changed = {case for case in LATE if call_seconds(calibration, *case) != bytes_only[case]}
    assert changed == {("int4", *shape, 16) for shape in SHAPES}
    assert "bandwidth model for `int4 CUDA` at batch 16 only." in MODEL


def test_the_results_page_sets_the_work_beside_the_arithmetic():
    record = load("cached-20261226.json")
    least = [1e6 * arithmetic_seconds(*case) for case in LATE]
    over, shares = {}, []
    for kind in ("kernel_seconds", "finished_seconds"):
        parts = card_parts(record, "calls", kind)
        work = {(p["path"], p["rows"], p["cols"], p["batch"]): p["from_cache"] for p in parts}
        ratios = [work[f"{c[0]} CUDA", *c[1:]] / arithmetic_seconds(*c) for c in LATE]
        most = max(
            arithmetic_seconds(fmt, *shape, 1) / work[f"{fmt} CUDA", *shape, 1]
            for fmt in REBUILD
            for shape in SHAPES
        )
        over[kind] = f"{min(ratios):.1f} to {max(ratios):.1f} times"
        shares += [100 / ratio for ratio in ratios]
    changes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"between {min(shares):.0f} and {max(shares):.0f} percent of the work" in changes
    ratio = statistics.mean(
        arithmetic_seconds("int4", *s, 16) / arithmetic_seconds("int8", *s, 16) for s in SHAPES
    )
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert (
        f"By that count it takes {min(least):.1f} to {max(least):.1f} microseconds there"
    ) in page
    assert (
        f"The work of the two kernels takes {over['kernel_seconds']} as long with the kernels "
        f"alone and {over['finished_seconds']} in the whole calls. At batch 16 the arithmetic of "
        f"`int4 CUDA` takes {ratio:.2f} times as long as that of `int8 CUDA`"
    ) in page
    # The last kind above is that of the whole calls.
    assert f"At batch 1 the count reaches {100 * most:.0f} percent of the work in the whole" in page
    # The ratio of the work is the one that the paragraphs before it give.
    given = re.search(r"takes 1\.79, 1\.77 and 1\.67 times as long as that of `int8 CUDA`", page)
    assert given and "and its work 1.67 to 1.79 times." in page
