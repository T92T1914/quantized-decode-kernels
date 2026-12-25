"""The records in results/ follow from their own samples."""

import json
import math
import statistics
from collections import Counter
from pathlib import Path

import pytest
from conftest import load_script

from quantized_decode_kernels import perplexity
from quantized_decode_kernels.report import (
    CALL,
    LAUNCHES,
    UNEXPLAINED,
    kernel_table,
    kernel_timings,
    launch_table,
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
