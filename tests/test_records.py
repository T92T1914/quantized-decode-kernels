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
    record = json.loads((RESULTS / "perplexity-20261224.json").read_text(encoding="utf-8"))
    assert len({s["path"] for s in record["scores"]}) == 6
    for s in record["scores"]:
        mean = s["negative_log_likelihood"] / s["predicted_tokens"]
        assert s["perplexity"] == pytest.approx(math.exp(mean), rel=1e-12)
    assert perplexity.table(record) in (ROOT / "docs" / "perplexity.md").read_text(encoding="utf-8")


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
