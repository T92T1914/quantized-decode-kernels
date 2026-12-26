"""The records in results/ follow from their own samples."""

import json
import math
import statistics
from collections import Counter
from pathlib import Path

import pytest
from conftest import load_script

from quantized_decode_kernels import perplexity
from quantized_decode_kernels.banks import COUNTED, read_seconds
from quantized_decode_kernels.cost import SHAPES
from quantized_decode_kernels.report import (
    CALL,
    CARD,
    LAUNCHES,
    UNEXPLAINED,
    card_parts,
    card_table,
    explain_with_parts,
    fit_table,
    kernel_table,
    kernel_timings,
    launch_table,
    split_table,
    step_savings,
    step_table,
    step_timings,
    tokens_table,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CALIBRATIONS = sorted(RESULTS.glob("bandwidth-*.json"))


def test_there_is_a_calibration_record():
    assert CALIBRATIONS


@pytest.mark.parametrize("file", CALIBRATIONS, ids=lambda f: f.name)
def test_a_calibration_record_follows_from_its_samples(file, monkeypatch):
    script = load_script("measure_bandwidth", monkeypatch)
    record = json.loads(file.read_text(encoding="utf-8"))
    assert len(record["copy_seconds"]) == len(record["floor_seconds"]) == script.SAMPLES
    floor = statistics.median(record["floor_seconds"])
    bandwidth = script.bandwidth_from(statistics.median(record["copy_seconds"]), floor)
    assert record["launch_floor_seconds"] == floor
    assert record["bandwidth_bytes_per_second"] == bandwidth
    assert record["predicted"] == script.predictions(bandwidth, floor)
    assert record["predicted_steps"] == script.step_predictions(bandwidth, floor)


def test_the_document_holds_the_recorded_perplexities():
    recorded, earlier, compared = (
        json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("perplexity-20261225", "perplexity-20261224", "int4-comparison-20261224")
    )
    for record, paths in ((recorded, 6), (earlier, 6), (compared, 5)):
        assert len({s["path"] for s in record["scores"]}) == len(record["scores"]) == paths
    for s in recorded["scores"] + earlier["scores"] + compared["scores"]:
        mean = s["negative_log_likelihood"] / s["predicted_tokens"]
        assert s["perplexity"] == pytest.approx(math.exp(mean), rel=1e-12)
    page = (ROOT / "docs" / "perplexity.md").read_text(encoding="utf-8")
    assert perplexity.table(recorded) in page
    assert perplexity.comparison_table(recorded, earlier, compared) in page
    # Both rules stand beside one score in 16 bits, so the two runs have to agree on it.
    other = [{**s, "perplexity": 9.0} for s in earlier["scores"]]
    with pytest.raises(ValueError, match="differ in 16 bits"):
        perplexity.comparison_table(recorded, {"scores": other}, compared)


def test_the_results_page_holds_the_recorded_kernel_times():
    record = json.loads((RESULTS / "kernels-20261224.json").read_text(encoding="utf-8"))
    calibration = json.loads((RESULTS / record["calibration"]).read_text(encoding="utf-8"))
    rows = kernel_timings(record, calibration)
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert kernel_table(rows) in page
    reasons = Counter(row["reason"] for row in rows)
    counts = f"Of the {len(rows)} timings, {reasons[None]} lie within 25 percent of the prediction"
    counts += f", {reasons[CALL]} are misses explained by the cost of a call"
    assert f"{counts} and {reasons[UNEXPLAINED]} are misses that are not explained." in page


def test_the_results_page_says_which_marks_rest_on_a_smallest_call_that_had_not_settled():
    record = json.loads((RESULTS / "kernels-20261224.json").read_text(encoding="utf-8"))
    calibration = json.loads((RESULTS / record["calibration"]).read_text(encoding="utf-8"))
    late = {**record, "smallest_calls": []}
    for call in record["smallest_calls"]:
        late["smallest_calls"].append({**call, "seconds": call["seconds"][36:]})
        shift = statistics.median(call["seconds"][36:]) - statistics.median(call["seconds"])
        if call["path"] == "int4 Triton":
            samples = [1e6 * s for s in call["seconds"]]
        else:
            assert abs(shift) < 0.2e-6

    def explained(record):
        rows = kernel_timings(record, calibration)
        return [r for r in rows if r["path"] == "int4 Triton" and r["reason"] == CALL]

    # The smallest cost of a call with which the rule still explains one of the marked misses.
    floor = calibration["launch_floor_seconds"]
    marked = explained(record)
    assert len(marked) == 4
    needed = 1e6 * min(r["measured"] / 1.25 - r["predicted"] + floor for r in marked)
    assert [(r["rows"], r["cols"], r["batch"]) for r in explained(late)] == [(2048, 2048, 2)]

    first, last = samples[:36], samples[36:]
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert (
        "Four of the 8 belong to `int4 Triton` and rest on a smallest call that had not settled."
    ) in page
    assert (
        f"Its first 36 samples took {min(first):.0f} to {max(first):.0f} microseconds and its "
        f"last 14 took {min(last):.0f} to {max(last):.0f}. The median of "
        f"{statistics.median(samples):.1f} therefore describes the earlier samples only. The rule "
        f"would need a cost of a call of at least {needed:.1f} microseconds to explain any of the "
        f"four. With the median of the last 14 samples, {statistics.median(last):.1f}, it explains "
        "none of them and one other miss of the path, 2048 by 2048 at batch 2."
    ) in page


def test_the_results_page_holds_the_recorded_decode_steps():
    record = json.loads((RESULTS / "decode-20261224.json").read_text(encoding="utf-8"))
    calibration = json.loads((RESULTS / record["calibration"]).read_text(encoding="utf-8"))
    steps = step_timings(record, calibration)
    savings = step_savings(steps, calibration)
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    for table in (tokens_table(steps), step_table(steps), launch_table(steps), step_table(savings)):
        assert table in page
    reasons = Counter(row["reason"] for row in steps)
    assert reasons[None] == 0
    counts = f"{reasons[LAUNCHES]} explained by launches and {reasons[UNEXPLAINED]} not explained"
    assert f"All {len(steps)} steps are misses, {counts}." in page
    reasons = Counter(row["reason"] for row in savings)
    counts = f"{reasons[None]} lie within 25 percent of the prediction, {reasons[LAUNCHES]} are"
    counts += f" misses explained by launches and {reasons[UNEXPLAINED]} are misses that are not"
    assert f"Of the {len(savings)} savings, {counts} explained." in page


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@pytest.fixture
def split():
    """The record of the parts, their medians and the timings of December 24 marked with them."""
    record = load("parts-20261226.json")
    timings, calibration = load("kernels-20261224.json"), load(record["calibration"])
    assert record["calibration"] == timings["calibration"]
    parts = card_parts(record)
    first = kernel_timings(timings, calibration)
    return record, parts, first, explain_with_parts(first, parts, calibration), calibration


@pytest.fixture
def section():
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    return page.split("## The parts of a call\n")[1].split("\n## ")[0]


def of_triton(rows):
    return [r for r in rows if r["path"].endswith("Triton")]


def test_the_record_of_the_parts_holds_every_case_and_the_count_of_the_model(split, monkeypatch):
    script = load_script("time_parts", monkeypatch)
    record, parts, first, _, _ = split
    case = ("path", "rows", "cols", "batch")
    assert [[p[key] for key in case] for p in parts] == [[r[key] for key in case] for r in first]
    assert len(record["card"]) == 2 * len(parts) == 180
    for t in record["card"]:
        assert len(t["card_seconds"]) == script.SAMPLES
        counted = read_seconds(*(t[key] for key in case)) if t["path"] in COUNTED else None
        assert t.get("read_seconds") == counted
    for c in record["smallest_calls"] + record["split_calls"]:
        assert c["settled"] and len(c["finished_seconds"]) == script.WINDOW


def test_the_results_page_marks_every_miss_by_its_parts(split, section):
    record, parts, first, rows, calibration = split
    for table in (fit_table(rows), card_table(parts), split_table(record, parts)):
        assert table in section
    reasons = Counter(row["reason"] for row in rows)
    misses = len(rows) - reasons[None]
    assert (
        f"Of the {misses} misses, {reasons[CARD]} are explained by work on the card, "
        f"{reasons[CALL]} by the cost of a call and {reasons[UNEXPLAINED]} are not explained."
    ) in section
    assert {r["path"] for r in rows if r["reason"] == CARD} == {"int4 Triton", "int8 Triton"}
    assert f"All {reasons[CARD]} belong to the Triton kernels." in section
    before = record["gpu_query_before"].splitlines()[-1].split(", ")
    assert f"The card was at {before[3].split()[0]} percent load before the run" in section
    assert f"at a clock of {before[5]}." in section
    both = [(a["path"], a["reason"], b["reason"]) for a, b in zip(first, rows, strict=True)]
    assert both.count(("int4 Triton", CALL, CARD)) == 4
    found = sum(a == UNEXPLAINED and b != UNEXPLAINED for _, a, b in both)
    ((old, new),) = [
        (a, b)
        for a, b in zip(first, rows, strict=True)
        if (a["reason"], b["reason"]) == (UNEXPLAINED, CALL)
    ]
    assert (new["path"], new["rows"], new["cols"], new["batch"]) == ("int4 torch", 2048, 2048, 16)
    assert (
        f"has a ratio of {new['measured'] / new['from_parts']:.2f}, just inside the limit of 1.25, "
        f"and moved from `n` to `c` because its smallest call took {1e6 * new['smallest_call']:.1f}"
        f" microseconds here and {1e6 * old['smallest_call']:.1f} on December 24."
    ) in section
    (outside,) = [
        r
        for r in rows
        if r["path"] == "int8 CUDA" and r["rows"] == r["cols"] and r["batch"] == 16
    ]
    assert outside["reason"] == UNEXPLAINED
    ratio = outside["measured"] / outside["from_parts"]
    assert f"has {ratio:.4f}, just outside the limit, and keeps `n`." in section
    (near,) = [
        r
        for r in rows
        if r["path"] == "int4 Triton" and r["rows"] == r["cols"] and r["batch"] == 2
    ]
    assert near["reason"] == CARD
    # With this cost of a call the timing would fit without the work on the card.
    needed = near["measured"] / 1.25 - near["predicted"] + calibration["launch_floor_seconds"]
    longer = 100 * (needed / near["smallest_call"] - 1)
    assert f"the mark `c` if its smallest call took {longer:.0f} percent longer." in section
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert f"A later run gives a reason for {found} of the 38 and for these four." in page
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"[{reasons[UNEXPLAINED]} of {len(rows)} kernel timings and 6 of 30 decode" in readme


def test_the_results_page_says_why_the_triton_kernels_are_slow(split, section):
    record, parts, _, rows, calibration = split
    calls = {c["path"]: c for c in record["smallest_calls"]}
    launch, whole = (
        {path: 1e6 * statistics.median(c[kind]) for path, c in calls.items()}
        for kind in ("launched_seconds", "finished_seconds")
    )
    others = [t for path, t in whole.items() if not path.endswith("Triton")]
    assert (
        f"The smallest call takes {whole['int4 Triton']:.1f} microseconds with `int4 Triton` and "
        f"{whole['int8 Triton']:.1f} with `int8 Triton`, and {launch['int4 Triton']:.1f} and "
        f"{launch['int8 Triton']:.1f} of them pass before the launch returns to Python. On the "
        f"other paths the smallest call takes {min(others):.1f} to {max(others):.1f} microseconds."
    ) in section
    triton = of_triton(parts)
    work = [1e6 * p[weights] for p in triton for weights in ("from_cache", "from_memory")]
    floor = calibration["launch_floor_seconds"]
    reading = [1e6 * (r["predicted"] - floor) for r in of_triton(rows)]
    assert (
        f"It takes {min(work):.0f} to {max(work):.0f} microseconds, while reading the bytes of the "
        f"same calls would take {min(reading):.1f} to {max(reading):.1f}."
    ) in section
    ratios = [p["from_memory"] / p["from_cache"] for p in triton]
    assert f"The work takes {min(ratios):.2f} to {max(ratios):.2f} times as long" in section
    close = sum(abs(r["measured"] / r["from_parts"] - 1) < 0.06 for r in of_triton(rows))
    assert f"come within 6 percent of {close} of the {len(triton)} Triton timings." in section
    square = [p for p in triton if p["rows"] == p["cols"]]
    share = [100 * p["smallest_call"] / (p["smallest_call"] + p["from_cache"]) for p in square]
    assert (
        f"On 2048 by 2048 the cost of a call is {min(share):.0f} to {max(share):.0f} percent"
    ) in section
    work = {
        (p["path"], p["rows"], p["cols"], p["batch"]): (p["from_cache"], p["read"]) for p in triton
    }
    shorter = []
    for (*layer, batch), (two, count) in work.items():
        if batch == 2:
            four, same = work[*layer, 4]
            assert count == same
            shorter.append(100 * (1 - two / four))
    assert f"is {min(shorter):.0f} to {max(shorter):.0f} percent shorter on every" in section
    cuda = [p for p in parts if p["path"].endswith("CUDA")]
    assert not any(p["reads_explain"] for p in cuda)
    assert f"None of the {len(cuda)} CUDA cases lies within 25 percent of the count" in section
    apart = [p for p in triton if not p["reads_explain"]]
    assert {(p["rows"], p["cols"], p["batch"]) for p in apart} == {(2048, 2048, 2)}
    assert f"For {len(triton) - len(apart)} of the {len(triton)} Triton cases" in section
    ratios = " and ".join(f"{p['from_cache'] / p['read']:.2f}" for p in apart)
    assert f"with ratios of {ratios}." in section


def test_the_protocol_says_what_the_records_before_it_already_show(split):
    record, _, first, _, _ = split
    model = (ROOT / "docs" / "model.md").read_text(encoding="utf-8")

    def ratios(work):
        return [f"{work['int4 CUDA', *s, 16] / work['int8 CUDA', *s, 16]:.2f}" for s in SHAPES]

    timed = {
        (r["path"], r["rows"], r["cols"], r["batch"]): r["measured"] - r["smallest_call"]
        for r in first
    }
    assert "ratios of {}, {} and {} at batch 16, in the order".format(*ratios(timed)) in model
    least = {c["path"]: min(c["card_seconds"]) for c in record["smallest_calls"]}
    shortest = {
        (c["path"], c["rows"], c["cols"], c["batch"]): min(c["card_seconds"]) - least[c["path"]]
        for c in record["card"]
        if c["weights"] == "cache"
    }
    assert "with cached weights, have ratios of {}, {} and {}.".format(*ratios(shortest)) in model


def test_the_results_page_describes_the_triton_timing_without_a_reason(split, section):
    record, _, _, rows, _ = split
    case = ("path", "rows", "cols", "batch")
    (left,) = [r for r in of_triton(rows) if r["reason"] == UNEXPLAINED]
    assert [left[key] for key in case] == ["int8 Triton", 2048, 2048, 1]
    (timing,) = [
        t
        for t in load("kernels-20261224.json")["timings"]
        if [t[key] for key in case] == [left[key] for key in case]
    ]
    (again,) = [
        t
        for t in record["split_calls"]
        if t["path"] == left["path"] and t["weights"] == "device memory"
    ]
    samples = [1e6 * s for s in timing["seconds"]]
    assert (
        f"lie between {min(samples):.0f} and {max(samples):.0f} microseconds with a median of "
        f"{statistics.median(samples):.1f}. The same call took "
        f"{1e6 * statistics.median(again['finished_seconds']):.1f} microseconds on December 26."
    ) in section
    (call,) = [c for c in record["smallest_calls"] if c["path"] == "int4 Triton"]
    windows = [1e6 * s for s in call["window_medians"]["finished_seconds"]]
    fall = f"from {windows[0]:.1f} to {windows[2]:.1f} microseconds"
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert f"fell {fall}" in section and f"began with a smaller fall, {fall}." in page
    assert max(windows[3:]) < 85
    (call,) = [c for c in record["smallest_calls"] if c["path"] == "int8 Triton"]
    windows = [1e6 * s for s in call["window_medians"]["finished_seconds"]]
    assert (
        f"had {sum(w > 85 for w in windows)} of {len(windows)} windows above 85, the highest at "
        f"{max(windows):.0f}."
    ) in section


def test_the_results_page_says_what_the_events_could_not_measure(split, section):
    record, parts, first, rows, calibration = split
    others = [p for p in parts if not p["path"].endswith("Triton")]
    cached, memory = (sum(p[k] < 0 for p in others) for k in ("from_cache", "from_memory"))
    assert (
        f"With cached weights it is negative in {cached} of the {len(others)} cases, and with "
        f"weights in device memory in {memory}."
    ) in section

    def extra(cases):
        """Microseconds of each sample beyond the shortest of its case, over all its calls."""
        for c in cases:
            least = min(c["card_seconds"])
            yield from (20 * 1e6 * (s - least) for s in c["card_seconds"])

    every = list(extra(record["smallest_calls"] + record["card"]))
    assert (
        f"Of all {len(every):,} samples, {sum(e > 100 for e in every):,} took over 100 "
        "microseconds longer than the shortest sample of their case, and the largest difference "
        f"was {round(max(every), -2):,.0f}."
    ) in section
    counts, above = {}, {}
    for wanted in (True, False):
        calls = [c for c in record["smallest_calls"] if c["path"].endswith("Triton") is wanted]
        found = list(extra(calls))
        counts[wanted] = sum(e > 100 for e in found), len(found)
        above[wanted] = [
            1e6 * (statistics.median(c["card_seconds"]) - min(c["card_seconds"])) for c in calls
        ]
    assert (
        "On the CUDA, `torch` and 16 bit paths {} of their {} samples contain such a difference, "
        "and the median that is subtracted lies {:.0f} to {:.0f} microseconds above the shortest "
        "sample.".format(*counts[False], min(above[False]), max(above[False]))
    ) in section
    assert (
        "On the Triton paths it is {} of {} samples and at most {:.1f} microseconds.".format(
            *counts[True], max(above[True])
        )
    ) in section
    triton, other = (
        statistics.median(
            e
            for e in extra(c for c in record["card"] if c["path"].endswith("Triton") is wanted)
            if e > 100
        )
        for wanted in (True, False)
    )
    assert (
        f"is {triton:.0f} for the Triton paths and {other:.0f} for the others"
    ) in section

    def shortest(cases):
        return [{**c, "card_seconds": [min(c["card_seconds"])]} for c in cases]

    least = card_parts({name: shortest(record[name]) for name in ("smallest_calls", "card")})
    change = max(
        abs(a[weights] / b[weights] - 1)
        for a, b in zip(of_triton(least), of_triton(parts), strict=True)
        for weights in ("from_cache", "from_memory")
    )
    assert f"the work of the Triton calls changes by at most {100 * change:.0f} percent" in section
    marked = explain_with_parts(first, least, calibration)
    assert [r["reason"] for r in of_triton(marked)] == [r["reason"] for r in of_triton(rows)]
    left = [
        (r["path"], b["reason"])
        for r, b in zip(rows, marked, strict=True)
        if r["reason"] == UNEXPLAINED and not r["path"].endswith("Triton")
    ]
    assert {path for path, _ in left} == {"int4 CUDA", "int8 CUDA", "int4 torch"}
    assert f"The {len(left)} misses of `int4 CUDA`, `int8 CUDA` and `int4 torch`" in section
    found = sum(reason == CARD for _, reason in left)
    assert f"With the shortest samples {found} of them would be explained by work" in section


def test_the_results_page_says_how_well_the_parts_add_up(split, section):
    record, parts, _, _, _ = split
    short = {}
    for t in record["split_calls"]:
        key = {"cache": "from_cache", "device memory": "from_memory"}[t["weights"]]
        case = ("path", "rows", "cols", "batch")
        (part,) = [p for p in parts if all(p[k] == t[k] for k in case)]
        total = part["smallest_call"] + part[key]
        missing = 100 * (1 - total / statistics.median(t["finished_seconds"]))
        short.setdefault(t["path"], []).append(missing)
    triton = short.pop("int4 Triton") + short.pop("int8 Triton")
    assert max(map(abs, triton)) < 7 and max(map(abs, short.pop("int4 CUDA"))) < 7
    assert "On the Triton paths the sum lies within 7 percent of the whole call." in section
    left = sum(short.values(), [])
    assert len(short) == 3
    assert (
        f"On the other three paths it is {min(left):.0f} to {max(left):.0f} percent too small."
    ) in section
