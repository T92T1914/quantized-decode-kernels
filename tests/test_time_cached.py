"""The script that times calls on cached weights. Stand ins replace the card and the profiler."""

import json
from types import SimpleNamespace

import pytest
import torch
from conftest import load_script

from quantized_decode_kernels.banks import read_seconds
from quantized_decode_kernels.cost import copies_to_time


def event(name, start, us, kind="kernel"):
    interval = SimpleNamespace(start=start, elapsed_us=lambda: us)
    return SimpleNamespace(name=name, activity_type=kind, time_range=interval)


@pytest.fixture
def script(monkeypatch):
    return load_script("time_cached", monkeypatch)


def test_the_kernels_of_a_call_are_added_up(script):
    # Two calls of two kernels, reported out of order and among events that are not kernels.
    events = [
        event("small", 30, 2.0),
        event("large", 0, 5.0),
        event("cudaLaunchKernel", 1, 90.0, "cuda_runtime"),
        event("small", 10, 1.0),
        event("large", 20, 6.0),
        event("Memset", 5, 70.0, "gpu_memset"),
    ]
    names, seconds = script.seconds_per_call(events, 2)
    assert names == ["large", "small"]
    assert seconds == [pytest.approx(6e-6), pytest.approx(8e-6)]


def test_only_the_last_calls_under_the_profiler_count(script, monkeypatch):
    calls = []

    class Profile:
        def __init__(self, activities):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

        def events(self):
            # The first 900 calls run at a third of the clock.
            return [event("k", i, 3.0 if i < 900 else 1.0) for i in range(len(calls))]

    monkeypatch.setattr(script, "profile", Profile)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("wait"))
    found = script.kernel_times(lambda: None)
    assert len(calls) == 1000 and found["kernels"] == ["k"]
    assert found["kernel_seconds"] == [pytest.approx(1e-6)] * 50
    assert found["kernel_window_medians"] == [pytest.approx(3e-6)] * 9 + [pytest.approx(1e-6)]


@pytest.mark.parametrize(
    "names", [[], ["a"], ["a", "b", "a"], ["a", "b"], ["a", "b", "b", "a"]], ids=len
)
def test_calls_with_different_kernels_stop_the_run(script, names):
    events = [event(name, start, 1.0) for start, name in enumerate(names)]
    with pytest.raises(SystemExit, match=f"saw {len(names)} kernels in 2 equal calls"):
        script.seconds_per_call(events, 2)


@pytest.fixture
def run(script, monkeypatch, tmp_path):
    """Runs the script with calls that note the matrix and the copy of it that they read."""
    helpers = script.time_kernels
    monkeypatch.setattr(helpers, "layer", lambda rows, cols: torch.full((rows, 1), cols))
    monkeypatch.setattr(helpers, "activations", lambda batch, cols: torch.zeros(batch, 1))
    monkeypatch.setattr(helpers, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(helpers, "refuse_a_changed_tree", lambda: None)
    monkeypatch.setattr(helpers, "committed_calibration", lambda path: ({}, "its commit"))
    monkeypatch.setattr(
        helpers, "describe_run", lambda record, name, commit: record.update(calibration=name.name)
    )
    monkeypatch.setattr(script, "card_state", lambda: "card state")
    monkeypatch.setattr("sys.argv", ["time_cached.py", "bandwidth.json", str(tmp_path / "out")])
    log, read = [], []

    def path(fmt):
        call = lambda x, w: read.append((len(w), int(w[0, 0]), len(x), w.data_ptr()))  # noqa: E731
        return SimpleNamespace(fmt=fmt, store=lambda dense: (dense,), call=call)

    def timing(kind):
        def timing(call):
            read.clear()
            for _ in range(200):
                call()
            ((*case, _),) = {(*r[:3], None) for r in read}
            log.append(kind)
            return {kind: [1.0], f"{kind} read": [*case, len({r[3] for r in read})]}

        return timing

    monkeypatch.setattr(script, "settled_call_times", timing("settled"))
    monkeypatch.setattr(script, "call_times", timing("whole"))

    def run(*names):
        script.main({name: path(name.split()[0]) for name in names}, timing("kernels"))
        return json.loads((tmp_path / "out").read_text(encoding="utf-8")), log

    return run


def test_a_run_times_every_case_from_memory_and_from_the_cache(run):
    record, log = run("int4 CUDA", "int4 torch")
    cases = record["calls"]
    assert len(cases) == 2 * 3 * 5 * 2
    assert len({(c["path"], c["rows"], c["cols"], c["batch"], c["weights"]) for c in cases}) == 60
    for case in cases:
        many = copies_to_time("int4", case["rows"], case["cols"])
        assert case["copies"] == {"device memory": many, "cache": 1}[case["weights"]]
        # The matrix, the batch and the number of copies of the calls that were timed.
        timed = [case[key] for key in ("rows", "cols", "batch", "copies")]
        assert case["whole read"] == case["kernels read"] == timed
        if case["path"] == "int4 CUDA":
            shape = case["rows"], case["cols"], case["batch"]
            assert case["read_seconds"] == read_seconds("int4 CUDA", *shape)
        else:
            assert "read_seconds" not in case
    assert [c["path"] for c in record["smallest_calls"]] == ["int4 CUDA", "int4 torch"]
    for call in record["smallest_calls"]:
        assert call["settled read"] == call["kernels read"] == [8, 128, 1, 1]
    narrow = [[r, 128, b] for r in (2048, 8192) for b in (1, 16)]
    assert [[c[k] for k in ("rows", "cols", "batch")] for c in record["narrow_calls"]] == narrow * 2
    assert [c["whole read"] for c in record["narrow_calls"]] == [[*n, 1] for n in narrow] * 2
    assert [c["kernels read"] for c in record["narrow_calls"]] == [[*n, 1] for n in narrow] * 2
    states = [s["timed"] for s in record["gpu_query_after_shape"]]
    assert states == ["whole calls"] * 6 + ["kernels"] * 6
    assert record["calibration"] == "bandwidth.json" and record["gpu_query_after"] == "card state"
    # The profiler starts only after the last whole call has been timed.
    assert log == (["settled"] + ["whole"] * 34) * 2 + ["kernels"] * 70


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_the_real_paths_run_through_the_script(script, monkeypatch):
    pytest.importorskip("triton")
    from quantized_decode_kernels.paths import PATHS

    monkeypatch.setattr(script, "SHAPES", [(2048, 2048)])
    for name in ("PROFILED", "WINDOW", "SAMPLES"):
        monkeypatch.setattr(script, name, 2)
    monkeypatch.setattr(script.time_kernels, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(script, "card_state", lambda: "not read")
    once = {"finished_seconds": [1.0]}
    monkeypatch.setattr(script, "settled_call_times", lambda call: call() is None or once)
    monkeypatch.setattr(script, "call_times", lambda call: call() is None or once)
    record = {}
    script.time_everything(PATHS, record, script.kernel_times)
    # The times are not looked at beyond being times.
    entries = record["calls"] + record["smallest_calls"] + record["narrow_calls"]
    assert len(entries) == len(PATHS) * (len(script.BATCHES) * 2 + 3)
    assert all(len(e["kernel_seconds"]) == 2 and min(e["kernel_seconds"]) > 0 for e in entries)
    assert all(len(e["kernels"]) == 1 for e in entries if e["path"] != "bf16 matmul")
