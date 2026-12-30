"""The records in results/ follow from their own samples."""

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import load_script

from quantized_decode_kernels import perplexity
from quantized_decode_kernels.banks import COUNTED, read_seconds
from quantized_decode_kernels.cost import SHAPES, whole_step_bytes
from quantized_decode_kernels.report import (
    CALL,
    CARD,
    LAUNCHES,
    UNEXPLAINED,
    card_parts,
    card_table,
    explain_with_parts,
    fit_table,
    is_miss,
    kernel_table,
    kernel_timings,
    launch_table,
    marks_of_both,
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
    scores = {s["path"]: s["perplexity"] for s in earlier["scores"] + compared["scores"]}
    searched, plain = scores["int4 searched range"], scores["int4 CUDA"]
    assert f"its perplexity is still higher, {searched:.3f} against {plain:.3f}." in page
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


def test_the_decoder_page_and_the_readme_hold_the_step_they_describe():
    record = json.loads((RESULTS / "decode-20261224.json").read_text(encoding="utf-8"))
    (step,) = [t for t in record["timings"] if (t["path"], t["batch"]) == ("int4 CUDA", 1)]
    whole, launched = (1e3 * statistics.median(step[k]) for k in ("seconds", "launched_seconds"))
    page = (ROOT / "docs" / "decoder.md").read_text(encoding="utf-8")
    assert (
        f"On December 24, 2026 a step of `int4 CUDA` at batch 1 took {whole:.2f} ms, against a "
        f"predicted {1e3 * step['predicted_seconds']:.2f}. Python needed {launched:.2f} ms to "
        "launch its work"
    ) in page
    bits = {"bf16": 16, "int8": 8, "int4": 4}
    read = [f"{whole_step_bytes(fmt, 1) / 1e9:.2f} GB in {n} bits" for fmt, n in bits.items()]
    assert "{}, {} and {}".format(*read) in (ROOT / "README.md").read_text(encoding="utf-8")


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


@pytest.fixture
def cached(split):
    """The record of the calls with cached weights and the marks that its two measures give."""
    record = load("cached-20261226.json")
    _, _, first, before, calibration = split
    assert load(record["calibration"]) == calibration
    whole = card_parts(record, "calls", "finished_seconds")
    alone = card_parts(record, "calls", "kernel_seconds")
    by_whole, by_alone = (explain_with_parts(first, p, calibration) for p in (whole, alone))
    return SimpleNamespace(
        record=record,
        first=first,
        before=before,
        whole={case_of(p): p for p in whole},
        alone={case_of(p): p for p in alone},
        by_whole={case_of(r): r for r in by_whole},
        rows=marks_of_both(by_alone, by_whole),
    )


@pytest.fixture
def cached_section():
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    return page.split("## Calls with cached weights\n")[1].split("\n## ")[0]


def case_of(row):
    return tuple(row[key] for key in ("path", "rows", "cols", "batch"))


def fit(row):
    return row["measured"] / row["from_parts"]


def test_the_record_of_cached_calls_holds_every_case_of_the_protocol(cached, monkeypatch):
    script = load_script("time_cached", monkeypatch)
    record = cached.record
    cases = {(*case_of(r), weights) for r in cached.first for weights in ("cache", "device memory")}
    assert {(*case_of(c), c["weights"]) for c in record["calls"]} == cases
    assert len(record["calls"]) == len(cases) == 180 and len(record["narrow_calls"]) == 24
    for c in record["calls"] + record["narrow_calls"] + record["smallest_calls"]:
        assert len(c["finished_seconds"]) == 200 and len(c["kernels"]) == 1
        assert len(c["kernel_seconds"]) == script.SAMPLES
    for c in record["calls"]:
        counted = read_seconds(*case_of(c)) if c["path"] in COUNTED else None
        assert c.get("read_seconds") == counted
    assert all(c["settled"] for c in record["smallest_calls"])


def test_the_results_page_marks_every_miss_by_the_calls_with_cached_weights(cached, cached_section):
    rows, section = cached.rows, cached_section
    assert fit_table(rows) in section
    before = cached.record["gpu_query_before"].splitlines()[-1].split(", ")
    assert (
        f"The card was at {before[3].split()[0]} percent load before the run, at a clock of "
        f"{before[5]}, and {int(before[4].split()[0]):,} MiB of its memory were in use."
    ) in section
    reasons = Counter(r["reason"] for r in rows)
    assert (
        f"Of the {len(rows) - reasons[None]} misses, {reasons[CARD]} are explained by work on the "
        f"card, {reasons[CALL]} by the cost of a call and {reasons[UNEXPLAINED]} are not explained."
    ) in section
    pairs = list(zip(cached.before, rows, strict=True))
    changed = {case_of(b): b["reason"] for a, b in pairs if a["reason"] != b["reason"]}
    assert all(a["reason"] == UNEXPLAINED for a, b in pairs if a["reason"] != b["reason"])
    larger = list(SHAPES)[1:]
    work = {("int4 CUDA", *shape, 8) for shape in SHAPES}
    work |= {(p, *s, 16) for p in ("int4 CUDA", "int4 torch", "int8 CUDA") for s in larger}
    assert changed == {**dict.fromkeys(work, CARD), ("int8 CUDA", 2048, 2048, 16): CALL}
    assert (
        f"The marks of {len(changed)} misses changed, all from `n`. Nine of them have the mark `w` "
        "now. These are `int4 CUDA` at batch 8 on all three shapes, and `int4 CUDA`, `int4 torch` "
        "and `int8 CUDA` at batch 16 on the two larger shapes. The tenth is `int8 CUDA` on 2048 by "
        "2048 at batch 16, with the mark `c`."
    ) in section
    assert len(work) == 9
    medians = {
        (*case_of(c), c["weights"]): statistics.median(c["finished_seconds"])
        for c in cached.record["calls"]
    }
    open_before = [
        case_of(r)
        for r in cached.before
        if r["reason"] == UNEXPLAINED and not r["path"].endswith("Triton")
    ]
    ratios = [medians[*case, "device memory"] / medians[*case, "cache"] for case in open_before]
    assert (
        f"The {len(open_before)} calls of `int4 CUDA`, `int8 CUDA` and `int4 torch` without a "
        f"reason took {min(ratios):.2f} to {max(ratios):.2f} times as long with weights in device "
        "memory as with cached weights."
    ) in section
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert f"A run after that gives one for {len(changed)} of the other 12" in page
    assert f"The calls with cached weights below give a reason for {len(changed)} of them." in page
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"[{reasons[UNEXPLAINED]} of {len(rows)} kernel timings and 6 of 30 decode" in readme
    late = [r for r in rows if r["path"].endswith("CUDA") and r["batch"] >= 8 and r["reason"]]
    assert (
        f"The CUDA kernels took over 25 percent longer than predicted in {len(late)} calls at "
        f"batch 8 and 16. In {sum(r['reason'] == CARD for r in late)} of them the reason is work "
        "on the card that remains with cached weights."
    ) in readme
    assert all(r["measured"] > 1.25 * r["predicted"] for r in late)


def test_the_results_page_says_that_the_new_mark_for_a_call_is_narrow(cached, cached_section):
    case = ("int8 CUDA", 2048, 2048, 16)
    (row,) = [r for r in cached.rows if case_of(r) == case]
    (earlier,) = [r for r in cached.before if case_of(r) == case]
    cost, cost_before = row["smallest_call"], earlier["smallest_call"]
    calibration = load(cached.record["calibration"])
    ratio = row["measured"] / (cost + row["predicted"] - calibration["launch_floor_seconds"])
    for parts in (cached.whole, cached.alone):
        for smallest, mark in ((cost, CALL), (cost_before, CARD)):
            part = {**parts[case], "smallest_call": smallest}
            (again,) = explain_with_parts([row], [part], calibration)
            assert again["reason"] == mark
    assert (
        f"The timing is {ratio:.3f} times the cost of a call and the reading of the bytes "
        f"together, just inside the limit of 1.25. The smallest call took {1e6 * cost:.1f} "
    ) in cached_section
    assert (
        "microseconds here and {0:.1f} in the run before, and with {0:.1f} the mark would be "
        "`w`.".format(1e6 * cost_before)
    ) in cached_section


def test_the_results_page_describes_the_two_misses_left(cached, cached_section):
    left = {case_of(r): r for r in cached.rows if r["reason"] == UNEXPLAINED}
    cuda, triton = ("int4 CUDA", 2048, 2048, 16), ("int8 Triton", 2048, 2048, 1)
    assert left.keys() == {cuda, triton}
    assert (
        "`int4 CUDA` on 2048 by 2048 at batch 16 has a ratio of "
        f"{fit(left[cuda]):.3f} with the kernels alone, just outside the limit of "
        f"0.75, and {fit(cached.by_whole[cuda]):.2f} with the whole calls."
    ) in cached_section
    (call,) = [c for c in cached.record["calls"] if (*case_of(c), c["weights"]) == (*cuda, "cache")]
    *early, last = (1e6 * w for w in call["kernel_window_medians"])
    assert len(early) == 9 and {f"{w:.1f}" for w in early} == {"23.5"}
    (least,) = [c for c in cached.record["smallest_calls"] if c["path"] == cuda[0]]
    work = early[0] / 1e6 - statistics.median(least["kernel_seconds"])
    ratio = left[cuda]["measured"] / (left[cuda]["smallest_call"] + work)
    assert not is_miss(ratio, 1)
    assert (
        f"The kernel took {early[0]:.1f} microseconds in the first 900 profiled calls and "
        f"{last:.1f} in the last 100, which hold the samples that count. With {early[0]:.1f} the "
        f"ratio would be {ratio:.2f} and the mark `w`."
    ) in cached_section
    assert (
        f"has {fit(left[triton]):.2f} with the kernels alone and "
        f"{fit(cached.by_whole[triton]):.2f} with the whole calls."
    ) in cached_section
    again = {case_of(c): c for c in cached.record["calls"] if c["weights"] == "device memory"}
    median = {case: 1e6 * statistics.median(c["finished_seconds"]) for case, c in again.items()}
    then = {case_of(r): 1e6 * r["measured"] for r in cached.first}
    assert (
        f"took {then[triton]:.1f} microseconds on December 24 and {median[triton]:.1f} in this run"
    ) in cached_section
    # Which medians from device memory did not repeat.
    ((far, now),) = [(c, m) for c, m in median.items() if is_miss(m, then[c])]
    assert far == ("int4 CUDA", 8192, 2048, 1)
    assert f"took {now:.1f} microseconds here and {then[far]:.1f} then" in cached_section
    samples = again[far]["finished_seconds"]
    quarters = [1e6 * statistics.median(samples[i : i + 50]) for i in range(0, 200, 50)]
    assert (
        f"the medians of its four quarters lie between {min(quarters):.1f} and {max(quarters):.1f}."
    ) in cached_section


def test_the_results_page_says_where_the_two_measures_of_the_work_differ(cached, cached_section):
    apart = [
        case
        for case, p in cached.whole.items()
        if is_miss(p["from_cache"], cached.alone[case]["from_cache"])
    ]
    square = [case for case in apart if case[1:3] == (2048, 2048)]
    assert (
        f"In {len(apart)} of the {len(cached.whole)} cases the work from the whole calls lies more "
        "than 25 percent away from that of the kernels alone. These are all "
        f"{len(square)} calls on 2048 by 2048 of the four paths without Triton, `int4 torch` on "
        "8192 by 2048 at batch 1 and 2, and `int4 CUDA` and `int4 torch` on 2048 by 8192 at batch "
        "1."
    ) in cached_section
    assert not any(case[0].endswith("Triton") for case in apart)
    shorter = [c for c in apart if cached.alone[c]["from_cache"] < cached.whole[c]["from_cache"]]
    assert shorter == [("int8 CUDA", 2048, 2048, 1)]
    assert (
        f"The kernels alone gave the longer work in {len(apart) - 1} of them, all but `int8 CUDA` "
        "on 2048 by 2048 at batch 1. A lower clock under the profiler would lengthen the work in "
        f"the other {len(square) - 1} on 2048 by 2048, but"
    ) in cached_section
    names = {("int4 CUDA", 2048, 8192, 1), ("int4 torch", 2048, 8192, 1)}
    names |= {("int4 torch", 8192, 2048, b) for b in (1, 2)}
    assert set(apart) - set(square) == names
    clocks = {}
    for s in cached.record["gpu_query_after_shape"]:
        if not s["path"].endswith("Triton"):
            clock = int(s["gpu_query"].splitlines()[-1].split(", ")[5].split()[0])
            clocks[s["timed"], s["path"], s["rows"], s["cols"]] = clock
    slow, usual = (
        [clock for case, clock in clocks.items() if (case[0], *case[2:]) == (timed, 2048, 2048)]
        for timed in ("kernels", "whole calls")
    )
    assert len(slow) == len(usual) == 4
    assert (
        f"After those profiled calls the card showed {min(slow):,} to {max(slow):,} MHz, and after "
        f"the whole calls on the same shape {min(usual):,} to {max(usual):,}."
    ) in cached_section
    paths = {case[0] for case in square}
    slower = [
        clocks["whole calls", path, 2048, 2048] / clocks["kernels", path, 2048, 2048]
        for path in paths
    ]
    longer = [
        cached.alone[case]["from_cache"] / cached.whole[case]["from_cache"]
        for case in square
        if case not in shorter
    ]
    assert (
        f"For one path that is a factor of {min(slower):.2f} to {max(slower):.2f}, while the work "
        f"differs by a factor of {min(longer):.2f} to {max(longer):.2f}."
    ) in cached_section
    assert {clocks["kernels", *case[:3]] for case in names} == {2865}
    assert (
        "For the four on the larger shapes the card showed 2,865 MHz after the profiled calls."
    ) in cached_section


def test_the_results_page_says_what_the_card_is_busy_with(cached, cached_section):
    alone, whole = cached.alone, cached.whole
    assert card_table(list(alone.values())) in cached_section

    def ratios(parts):
        work = {key: p["from_cache"] for key, p in parts.items()}
        return [work["int4 CUDA", *s, 16] / work["int8 CUDA", *s, 16] for s in SHAPES]

    # The rule of docs/model.md for the counted reads, on all three shapes.
    assert all(1.5 < ratio < 2.5 for ratio in ratios(alone))
    assert (
        "At batch 16 the work of `int4 CUDA` takes {:.2f}, {:.2f} and {:.2f} times as long as that "
        "of `int8 CUDA`".format(*ratios(alone))
    ) in cached_section
    assert "{:.2f}, {:.2f} and {:.2f} times in the whole calls.".format(
        *ratios(whole)
    ) in cached_section
    cuda = [p for p in alone.values() if p["path"].endswith("CUDA")]
    fits = [p for p in cuda if p["reads_explain"]]
    assert {case_of(p) for p in fits} == {
        ("int4 CUDA", *s, b) for s in list(SHAPES)[1:] for b in (4, 8, 16)
    }

    def over(parts, path, shapes, batches=(1, 2, 4, 8, 16)):
        chosen = [parts[path, *s, b] for s in shapes for b in batches]
        ratios = [p["from_cache"] / p["read"] for p in chosen]
        return f"{min(ratios):.2f} to {max(ratios):.2f}"

    square, *larger = SHAPES
    near = alone["int4 CUDA", 8192, 2048, 2]
    near = near["from_cache"] / near["read"]
    assert (
        "With the kernels alone the counted reads explain the amount of the work in "
        f"{len(fits)} of the {len(cuda)} CUDA cases, and with the whole calls in "
        f"{sum(p['reads_explain'] for p in whole.values() if p['path'].endswith('CUDA'))}. The "
        f"{len(fits)} are `int4 CUDA` on the two larger shapes from batch 4 on, with "
        f"{over(alone, 'int4 CUDA', larger, (4, 8, 16))} times the count. On 8192 by 2048 at batch "
        f"2 it has {near:.4f}, just outside the limit. On 2048 by 2048 its work "
        f"takes {over(alone, 'int4 CUDA', [square])} times the count, and "
        f"{over(whole, 'int4 CUDA', [square])} times in the whole calls."
    ) in cached_section
    least = [over(parts, "int8 CUDA", SHAPES).split()[0] for parts in (alone, whole)]
    assert (
        "takes at least {} times the count with the kernels alone and at least {} times in the "
        "whole calls.".format(*least)
    ) in cached_section
    triton = [
        sum(p["reads_explain"] for p in parts.values() if p["path"].endswith("Triton"))
        for parts in (alone, whole)
    ]
    assert (
        "within 25 percent of the count in all {} cases, and in {} of them in the whole "
        "calls.".format(*triton)
    ) in cached_section
    assert triton[0] == 2 * len(SHAPES) * 5


def test_the_results_page_says_what_calls_on_128_columns_take(cached, cached_section):
    calls = {(c["path"], c["rows"], c["batch"]): c for c in cached.record["narrow_calls"]}
    smallest = {c["path"]: c for c in cached.record["smallest_calls"]}

    def beyond(path, kind, rows=8192, batch=16):
        both = calls[path, rows, batch], smallest[path]
        narrow, least = (1e6 * statistics.median(c[kind]) for c in both)
        return narrow - least

    paths = "int4 CUDA", "int8 CUDA"
    rows = [beyond(path, "finished_seconds") for path in paths]
    full = [1e6 * cached.whole[path, 8192, 2048, 16]["from_cache"] for path in paths]
    assert (
        "took {:.1f} microseconds longer than the smallest call with `int4 CUDA` and {:.1f} with "
        "`int8 CUDA`, as whole calls without the profiler.".format(*rows)
    ) in cached_section
    assert (
        "its work took {:.1f} and {:.1f} microseconds in the whole calls.".format(*full)
    ) in cached_section
    count = [1e6 * cached.whole[path, 8192, 2048, 16]["read"] for path in paths]
    sums = [a + b for a, b in zip(count, rows, strict=True)]
    assert all(a > b for a, b in zip(sums, full, strict=True))
    assert (
        "add up to {:.1f} and {:.1f} microseconds, more than the work of the layer.".format(*sums)
    ) in cached_section
    # The upper estimate that docs/model.md defines for what the profiler adds.
    assert "In the profiler the same two calls took {:.1f} and {:.1f} microseconds longer".format(
        *(beyond(path, "kernel_seconds") for path in paths)
    ) in cached_section
    added = max(
        beyond(path, "kernel_seconds", rows, batch) - beyond(path, "finished_seconds", rows, batch)
        for path, rows, batch in calls
        if path in paths
    )
    layers = {True: [], False: []}
    for case, p in cached.alone.items():
        if case[0] in paths:
            longer = 1e6 * (p["from_cache"] - cached.whole[case]["from_cache"])
            layers[case[1] == case[2]].append(longer)
    assert (
        f"came out at most {added:.1f} microseconds longer than in the whole calls. For a layer it "
        f"was at most {max(layers[False]):.1f} on the two larger shapes and "
        f"{max(layers[True]):.1f} on 2048 by 2048."
    ) in cached_section
