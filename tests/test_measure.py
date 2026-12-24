"""The results file of the calibration script. A stand in replaces torch, so no card is used."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_bandwidth.py"


def load(monkeypatch, out):
    spec = importlib.util.spec_from_file_location("measure_bandwidth", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    card = MagicMock()
    card.__version__ = "stand in"
    card.version.cuda = "stand in"
    monkeypatch.setattr(script, "torch", card)
    monkeypatch.setattr(script, "command", lambda *args: "")
    monkeypatch.setattr(script.metadata, "version", lambda name: "stand in")
    monkeypatch.setattr("sys.argv", ["measure_bandwidth.py", str(out)])
    return script


def fake_samples(monkeypatch, script):
    medians = iter([[2.0], [1.0]])
    monkeypatch.setattr(script, "timed", lambda operation: next(medians))


def test_a_run_creates_the_folder_and_writes_the_record(monkeypatch, tmp_path):
    out = tmp_path / "results" / "bandwidth.json"
    script = load(monkeypatch, out)
    fake_samples(monkeypatch, script)
    script.main()
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["bandwidth_bytes_per_second"] == 2 * script.COPY_BYTES
    assert record["launch_floor_seconds"] == 1.0


def test_the_record_holds_the_predictions_of_both_timing_scripts(monkeypatch, tmp_path):
    out = tmp_path / "bandwidth.json"
    script = load(monkeypatch, out)
    fake_samples(monkeypatch, script)
    script.main()
    record = json.loads(out.read_text(encoding="utf-8"))
    measured = record["bandwidth_bytes_per_second"], record["launch_floor_seconds"]
    assert record["predicted"] == script.predictions(*measured)
    assert record["predicted_steps"] == script.step_predictions(*measured)


def test_a_failed_run_leaves_no_file(monkeypatch, tmp_path):
    out = tmp_path / "bandwidth.json"
    script = load(monkeypatch, out)
    script.torch.ones.side_effect = RuntimeError("out of memory")
    with pytest.raises(RuntimeError):
        script.main()
    assert not out.exists()


def test_an_existing_file_is_kept(monkeypatch, tmp_path):
    out = tmp_path / "bandwidth.json"
    out.write_text("earlier run", encoding="utf-8")
    script = load(monkeypatch, out)
    with pytest.raises(FileExistsError):
        script.main()
    assert out.read_text(encoding="utf-8") == "earlier run"


def test_a_sample_is_one_operation_and_the_wait_for_the_card(monkeypatch, tmp_path):
    script = load(monkeypatch, tmp_path / "unused.json")
    events = []

    def clock():
        events.append("clock")
        return float(len(events))

    script.torch.cuda.synchronize.side_effect = lambda: events.append("wait")
    monkeypatch.setattr(script, "time", SimpleNamespace(perf_counter=clock))
    samples = script.timed(lambda: events.append("run"))
    assert events == ["run"] * 10 + ["wait"] + ["clock", "run", "wait", "clock"] * 50
    assert samples == [3.0] * 50
