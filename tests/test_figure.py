"""The figure in docs/figures holds the numbers of the records."""

import json
import math
import statistics
from pathlib import Path

import pytest
from conftest import load_script

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"


@pytest.fixture
def script(monkeypatch):
    return load_script("draw_figure", monkeypatch)


@pytest.fixture
def receipt():
    return json.loads((FIGURES / "times.json").read_text(encoding="utf-8"))


def test_the_figure_holds_the_medians_of_the_records_over_their_predictions(receipt):
    """Computed from the samples here, without the code that drew the figure."""
    drawn = {row["path"]: row for row in receipt["rows"]}
    assert len(drawn) == 6
    for kind, name, count in (("calls", "kernels", 15), ("steps", "decode", 5)):
        record = json.loads((ROOT / "results" / f"{name}-20261224.json").read_text("utf-8"))
        ratios = {}
        for t in record["timings"]:
            ratio = statistics.median(t["seconds"]) / t["predicted_seconds"]
            ratios.setdefault(t["path"], []).append(ratio)
        assert ratios.keys() == drawn.keys()
        for path, expected in ratios.items():
            assert len(expected) == count
            assert drawn[path][kind] == pytest.approx(expected, abs=1e-4)
    record = json.loads((ROOT / "results" / "perplexity-20261225.json").read_text("utf-8"))
    for s in record["scores"]:
        mean = s["negative_log_likelihood"] / s["predicted_tokens"]
        assert drawn[s["path"]]["perplexity"] == pytest.approx(math.exp(mean), abs=1e-3)


def test_the_receipt_matches_the_records_the_code_and_the_figures(script, receipt):
    assert receipt["rows"] == script.figure_data()
    assert receipt["fonts"] == script.FONTS
    assert receipt["sources"] == {name: script.digest(ROOT / name) for name in script.SOURCES}
    names = {f"times-{edition}.{kind}" for edition in script.EDITIONS for kind in ("svg", "png")}
    assert receipt["outputs"] == {name: script.digest(FIGURES / name) for name in names}
