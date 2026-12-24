"""The timing script. Stand ins replace the card, so nothing here is a measurement."""

import json
import subprocess
from types import SimpleNamespace

import pytest
import torch

from quantized_decode_kernels.cost import copies_to_time


@pytest.fixture
def script(monkeypatch, time_kernels):
    monkeypatch.setattr(time_kernels, "layer", lambda rows, cols: torch.zeros(rows, 1))
    monkeypatch.setattr(time_kernels, "activations", lambda batch, cols: torch.zeros(batch, 1))
    monkeypatch.setattr(time_kernels, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return time_kernels


def path(fmt="int4", call=lambda x, w: None):
    return SimpleNamespace(fmt=fmt, store=lambda dense: (dense,), call=call)


def test_every_call_reads_the_next_copy(script, monkeypatch):
    read = []
    monkeypatch.setattr(script, "timed", lambda operation: [operation() for _ in range(7)])
    watched = path(call=lambda x, w: read.append((w.data_ptr(), len(x))))
    # The clock passes the settling time of one second after two calls.
    clock = iter([0.0, 0.5, 0.9, 1.1])
    monkeypatch.setattr(script, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(script, "SETTLE_SECONDS", 1.0)
    assert [batch for batch, _ in script.time_path(watched, 8, 128, 3, [1, 2])] == [1, 2]
    copies = [copy for copy, _ in read]
    assert len(set(copies[:3])) == 3
    assert copies == (copies[:3] * 6)[:18]
    # One call for each batch size and the settling calls come before the first timing.
    assert [batch for _, batch in read] == [1, 2] + [1, 1] + [1] * 7 + [2] * 7


def test_a_timing_reads_as_many_copies_as_it_records(script, monkeypatch):
    read = set()
    monkeypatch.setattr(script, "SHAPES", [(8192, 2048)])
    monkeypatch.setattr(script, "BATCHES", [1])
    monkeypatch.setattr(script, "card_state", lambda: "stand in")
    monkeypatch.setattr(script, "timed", lambda operation: [operation() or 1.0 for _ in range(50)])
    watched = path(call=lambda x, w: read.add(w.data_ptr()) if len(w) == 8192 else None)
    record = {}
    script.time_everything({"one": watched}, {("int4", 8192, 2048, 1): 1.0}, record)
    assert record["timings"][0]["copies"] == len(read) == 35


class Machine:
    """Stands in for Git and nvidia-smi. `changed` and `foreign` are the two states to refuse."""

    def __init__(self, changed="", foreign=False):
        self.changed, self.foreign = changed, foreign

    def __call__(self, *args):
        if args[:2] == ("git", "status"):
            return self.changed
        if args[:2] == ("git", "merge-base"):
            assert args[2:] == ("--is-ancestor", "protocol commit", "HEAD")
            if self.foreign:
                raise subprocess.CalledProcessError(1, args)
        return {"rev-parse": "head commit", "log": "calibration commit"}.get(args[1], "card state")


@pytest.fixture
def start(script, monkeypatch, tmp_path):
    from measure_bandwidth import predictions

    out = tmp_path / "results" / "kernels.json"

    def start(machine, cases=slice(None)):
        calibration = tmp_path / "bandwidth.json"
        record = {"protocol_commit": "protocol commit", "predicted": predictions(1e9, 1e-5)[cases]}
        calibration.write_text(json.dumps(record), encoding="utf-8")
        monkeypatch.setattr(script, "command", machine)
        monkeypatch.setattr(script, "card_state", lambda: machine("nvidia-smi", "query"))
        monkeypatch.setattr(script.metadata, "version", lambda name: f"version of {name}")
        monkeypatch.setattr(script, "timed", lambda operation: [3e-3, 1e-3, 2e-3])
        monkeypatch.setattr("sys.argv", ["time_kernels.py", str(calibration), str(out)])
        script.main({"one": path("int4"), "two": path("bf16")})
        return json.loads(out.read_text(encoding="utf-8"))

    start.out = out
    return start


def test_a_run_writes_every_case_beside_its_prediction(start):
    record = start(Machine())
    timings = record["timings"]
    assert [t["path"] for t in timings] == ["one"] * 15 + ["two"] * 15
    assert record["smallest_calls"][0] == {"path": "one", "seconds": [3e-3, 1e-3, 2e-3]}
    # Two rows by hand: 8192 by 2048 in 4 bits at batch 16, and 2048 by 2048 in 16 bits at batch 1.
    first, second = timings[9], timings[15]
    assert (first["rows"], first["cols"], first["batch"]) == (8192, 2048, 16)
    assert first["bytes"] == 9240576
    assert first["copies"] == copies_to_time("int4", 8192, 2048)
    assert first["predicted_seconds"] == pytest.approx(1e-5 + 9240576e-9)
    assert first["measured_over_predicted"] == pytest.approx(2e-3 / (1e-5 + 9240576e-9))
    assert (second["format"], second["batch"], second["bytes"]) == ("bf16", 1, 8396800)


def test_a_run_names_where_it_came_from(start):
    record = start(Machine())
    assert record["commit"] == "head commit"
    assert (record["calibration"], record["calibration_commit"]) == (
        "bandwidth.json",
        "calibration commit",
    )
    assert record["torch"] == torch.__version__ and record["cuda"] == torch.version.cuda
    assert record["triton_windows"] == "version of triton-windows" and record["windows"]
    assert record["gpu_query_before"] == record["gpu_query_after"] == "card state"
    assert [s["gpu_query"] for s in record["gpu_query_after_shape"]] == ["card state"] * 6


@pytest.mark.parametrize(
    "machine, cases, error",
    [
        (Machine(changed=" M csrc/kernels.cu"), slice(None), SystemExit),
        (Machine(foreign=True), slice(None), subprocess.CalledProcessError),
        (Machine(), slice(-1), SystemExit),
    ],
    ids=["changed tree", "calibration from another history", "a prediction is missing"],
)
def test_a_run_that_cannot_be_traced_is_refused(start, machine, cases, error):
    with pytest.raises(error):
        start(machine, cases)
    assert not start.out.exists()


def test_a_calibration_that_is_not_committed_is_refused(script, tmp_path):
    calibration = tmp_path / "bandwidth.json"
    calibration.write_text("{}", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):
        script.committed_calibration(calibration)
