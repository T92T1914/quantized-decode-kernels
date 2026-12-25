"""The script that splits a call. Stand ins replace the card, so nothing here is a measurement."""

import json
from types import SimpleNamespace

import pytest
import torch
from conftest import load_script

from quantized_decode_kernels.banks import read_seconds
from quantized_decode_kernels.cost import copies_to_time


class Card:
    """A clock that calls and waits move forward. The card starts a call when it is free."""

    LAUNCH, HOLD = 3.0, 1000.0

    def __init__(self, work=lambda x, w: 5.0):
        self.now, self.free, self.work = 0.0, 0.0, work

    def call(self, x, w):
        self.now += self.LAUNCH
        self.free = max(self.free, self.now) + self.work(x, w)

    def hold(self, copies):
        self.free = max(self.free, self.now) + self.HOLD * copies

    def wait(self):
        self.now = max(self.now, self.free)

    def event(self):
        card = self

        class Event:
            def record(self):
                self.at = max(card.free, card.now)

            def query(self):
                return card.now >= self.at

            def synchronize(self):
                card.wait()

            def elapsed_time(self, other):
                return 1e3 * (other.at - self.at)

        return Event()


@pytest.fixture
def card():
    return Card()


@pytest.fixture
def script(monkeypatch, card):
    script = load_script("time_parts", monkeypatch)
    monkeypatch.setattr(torch.cuda, "synchronize", card.wait)
    monkeypatch.setattr(script, "time", SimpleNamespace(perf_counter=lambda: card.now))
    return script


def test_the_launch_ends_before_the_card_does(script, card):
    times = script.call_times(lambda: card.call(None, None))
    assert times["launched_seconds"] == [3.0] * script.WINDOW
    assert times["finished_seconds"] == [8.0] * script.WINDOW


def test_the_work_on_the_card_holds_no_launch(script, card):
    # A launch of 3 seconds would show if the card had to wait for one between the events.
    times = script.card_times(lambda: card.call(None, None), card.hold, card.event)
    assert times == {"card_seconds": [5.0] * script.SAMPLES, "samples_thrown_away": 0}


def test_a_sample_that_reached_the_first_event_early_is_thrown_away(script, card):
    copies = []

    def hold(count):
        copies.append(count)
        # 22 launches take 66 seconds, which two of these copies do not cover.
        card.free = max(card.free, card.now) + 5.0 * count

    times = script.card_times(lambda: card.call(None, None), hold, card.event)
    assert times == {"card_seconds": [5.0] * script.SAMPLES, "samples_thrown_away": 2}
    # The card is held for longer after each of them, and stays held for that long.
    first = script.HOLD_COPIES
    assert copies == [first, 2 * first] + [3 * first] * script.SAMPLES


def test_the_work_counts_only_once_the_weights_are_back_in_the_cache(script, card):
    cold = []

    def hold(copies):
        card.hold(copies)
        cold[:] = [True, True]

    card.work = lambda x, w: 50.0 if cold and cold.pop() else 5.0
    times = script.card_times(lambda: card.call(None, None), hold, card.event)
    assert times["card_seconds"] == [5.0] * script.SAMPLES


def test_a_card_that_never_waits_stops_the_run(script, card):
    with pytest.raises(SystemExit, match="finishing its copy"):
        script.card_times(lambda: card.call(None, None), lambda copies: None, card.event)


@pytest.fixture
def windows(script, card, monkeypatch):
    """Replaces the timing of a window of calls by the next of these times, half a second each."""

    def windows(medians):
        medians = iter(medians)

        def call_times(call):
            card.now += 0.5
            time = next(medians)
            return {"launched_seconds": [time / 2] * 3, "finished_seconds": [time] * 3}

        monkeypatch.setattr(script, "call_times", call_times)
        return script.settled_call_times(None)

    return windows


def test_a_call_that_is_slow_for_two_seconds_has_not_settled(windows):
    # Four windows agree at the time from which `int4 Triton` fell on December 24.
    times = windows([165.0] * 4 + [75.0] * 9 + [74.0])
    assert times["settled"] and times["finished_seconds"] == [74.0] * 3
    assert times["window_medians"]["finished_seconds"] == [165.0] * 4 + [75.0] * 9 + [74.0]
    assert times["window_medians"]["launched_seconds"][0] == 82.5


def test_a_steady_call_is_timed_for_the_whole_span(windows, script):
    times = windows([75.0, 80.0] * 100)
    assert times["settled"]
    assert len(times["window_medians"]["finished_seconds"]) == script.SPAN / 0.5


def test_a_call_that_never_settles_is_marked(windows, script):
    times = windows([75.0, 90.0] * 100)
    assert not times["settled"]
    assert len(times["window_medians"]["finished_seconds"]) == script.LONGEST / 0.5


@pytest.fixture
def run(script, card, monkeypatch, tmp_path):
    helpers = script.time_kernels
    monkeypatch.setattr(helpers, "layer", lambda rows, cols: torch.zeros(rows, 1))
    monkeypatch.setattr(helpers, "activations", lambda batch, cols: torch.zeros(batch, 1))
    monkeypatch.setattr(helpers, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(script, "LAST", 1)
    monkeypatch.setattr(helpers, "refuse_a_changed_tree", lambda: None)
    monkeypatch.setattr(helpers, "committed_calibration", lambda path: ({}, "its commit"))
    monkeypatch.setattr(
        helpers, "describe_run", lambda record, name, commit: record.update(calibration=name.name)
    )
    monkeypatch.setattr(script, "card_state", lambda: "card state")
    monkeypatch.setattr("sys.argv", ["time_parts.py", "bandwidth.json", str(tmp_path / "out.json")])

    def run(paths):
        script.main(paths, card.hold, card.event)
        return json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))

    return run


def path(fmt, card):
    return SimpleNamespace(fmt=fmt, store=lambda dense: (dense,), call=card.call)


def test_a_run_times_every_case_from_memory_and_from_the_cache(run, card):
    record = run({"int4 CUDA": path("int4", card), "int4 torch": path("int4", card)})
    cases = record["card"]
    assert len(cases) == 2 * 3 * 5 * 2
    assert len({(c["path"], c["rows"], c["cols"], c["batch"], c["weights"]) for c in cases}) == 60
    for case in cases:
        many = copies_to_time("int4", case["rows"], case["cols"])
        assert case["copies"] == {"device memory": many, "cache": 1}[case["weights"]]
        if case["path"] == "int4 CUDA":
            shape = case["rows"], case["cols"], case["batch"]
            assert case["read_seconds"] == read_seconds("int4 CUDA", *shape)
        else:
            assert "read_seconds" not in case
    assert [c["path"] for c in record["smallest_calls"]] == ["int4 CUDA", "int4 torch"]
    assert [c["weights"] for c in record["split_calls"]] == ["device memory", "cache"] * 2
    assert record["calibration"] == "bandwidth.json" and record["gpu_query_after"] == "card state"


def test_the_card_works_on_as_many_copies_as_the_record_says(run, card, script, monkeypatch):
    read = []
    card.work = lambda x, w: read.append(w.data_ptr()) or 5.0

    def copies_read(call, hold, event):
        read.clear()
        for _ in range(500):
            call()
        return {"copies_read": len(set(read))}

    monkeypatch.setattr(script, "card_times", copies_read)
    cases = run({"int4 CUDA": path("int4", card)})["card"]
    assert [c["copies_read"] for c in cases] == [c["copies"] for c in cases]
    assert {c["copies"] for c in cases if c["rows"] == 8192} == {35, 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_the_real_paths_run_through_the_script(monkeypatch):
    pytest.importorskip("triton")
    from quantized_decode_kernels.paths import PATHS

    script = load_script("time_parts", monkeypatch)
    for name in ("WINDOW", "SAMPLES", "HOLD_COPIES", "LAST"):
        monkeypatch.setattr(script, name, 1)
    monkeypatch.setattr(script, "SPAN", 0)
    monkeypatch.setattr(script, "SHAPES", [(2048, 2048)])
    monkeypatch.setattr(script, "CALLS", 2)
    monkeypatch.setattr(script.time_kernels, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(script, "card_state", lambda: "not read")
    record = {}
    script.time_everything(PATHS, record, script.holder(), script.timed_event)
    # The times are not looked at beyond being times.
    assert len(record["card"]) == len(PATHS) * len(script.BATCHES) * 2
    assert all(len(c["card_seconds"]) == 1 and c["card_seconds"][0] > 0 for c in record["card"])
    assert [c["path"] for c in record["smallest_calls"]] == list(PATHS)
