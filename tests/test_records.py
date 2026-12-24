"""The records in results/ follow from their own samples."""

import json
import math
import statistics
from pathlib import Path

import pytest
from conftest import load_script

from quantized_decode_kernels import perplexity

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
    recorded, compared = (
        json.loads((RESULTS / f"{name}-20261224.json").read_text(encoding="utf-8"))
        for name in ("perplexity", "int4-comparison")
    )
    assert len({s["path"] for s in recorded["scores"]}) == 6
    assert len({s["path"] for s in compared["scores"]}) == 5
    for s in recorded["scores"] + compared["scores"]:
        mean = s["negative_log_likelihood"] / s["predicted_tokens"]
        assert s["perplexity"] == pytest.approx(math.exp(mean), rel=1e-12)
    page = (ROOT / "docs" / "perplexity.md").read_text(encoding="utf-8")
    assert perplexity.table(recorded) in page
    assert perplexity.comparison_table(recorded, compared) in page
