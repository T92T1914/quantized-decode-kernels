"""The timing script of the decode step. Stand ins replace the card and the clock."""

import hashlib
import json
import sys

import pytest
import torch
from conftest import Dense

from quantized_decode_kernels.cost import BATCHES, CACHED_TOKENS
from quantized_decode_kernels.decoder import Decoder


def test_the_prediction_counts_the_cache_of_the_middle_sample(time_decode):
    middle = time_decode.PROMPT + time_decode.WARMUP + time_decode.SAMPLES // 2
    assert middle == CACHED_TOKENS


@pytest.fixture
def script(time_decode, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(time_decode, "WARMUP", 2)
    monkeypatch.setattr(time_decode, "SAMPLES", 3)
    return time_decode


def test_each_step_decodes_the_token_after_the_one_before(script, folder):
    decoder = Decoder(folder, Dense(), "cpu")
    step = script.decoding(decoder, 2)
    decoded = torch.cat([step() for _ in range(5)], dim=1)
    prompt = torch.randint(300, (2, script.PROMPT), generator=torch.Generator().manual_seed(2))
    for _ in range(6):
        best = decoder.scores(decoder(prompt)[:, -1]).argmax(-1, keepdim=True)
        prompt = torch.cat((prompt, best), dim=1)
    assert torch.equal(decoded, prompt[:, script.PROMPT + 1 :])
    # The cache has room for exactly the steps of one timing.
    with pytest.raises(ValueError, match="do not fit"):
        step()


def test_a_sample_has_the_launch_and_the_whole_step(script, monkeypatch):
    now, events = [0.0], []

    def pass_time(name, seconds):
        events.append(name)
        now[0] += seconds

    monkeypatch.setattr(script.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pass_time("wait", 2.0))
    launched, finished = script.time_steps(lambda: pass_time("step", 1.0))
    assert (launched, finished) == ([1.0] * 3, [3.0] * 3)
    assert events == ["step"] * 2 + ["wait"] + ["step", "wait"] * 3


@pytest.fixture
def start(script, monkeypatch, tmp_path, folder):
    shared = sys.modules["time_kernels"]
    out = tmp_path / "results" / "decode.json"
    hashes = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in script.MODEL
    }

    def start(changed="", model=hashes, steps=slice(None)):
        # Five batch sizes of a path run once before the five whose times are kept. The last step
        # of the second path takes longer to launch than the 3.98 milliseconds predicted for it.
        first, kept = ([9.0] * 3, [9.0] * 3), ([1e-3] * 3, [4e-3, 2e-3, 3e-3])
        slower, limited = ([1e-3] * 3, [5e-3] * 3), ([4.1e-3] * 3, [5e-3] * 3)
        samples = iter([first] * 5 + [kept] * 5 + [first] * 5 + [slower] * 4 + [limited])
        calibration = tmp_path / "bandwidth.json"
        predicted = sys.modules["measure_bandwidth"].step_predictions(1e12, 1e-5)
        record = {"protocol_commit": "protocol commit", "predicted_steps": predicted[steps]}
        calibration.write_text(json.dumps(record), encoding="utf-8")

        def command(*args):
            return changed if args[:2] == ("git", "status") else f"answer to {args[1]}"

        monkeypatch.setattr(shared, "command", command)
        monkeypatch.setattr(shared, "card_state", lambda: "card state")
        monkeypatch.setattr(script, "card_state", lambda: "card state")
        monkeypatch.setattr(shared.metadata, "version", lambda name: f"version of {name}")
        monkeypatch.setattr(script, "MODEL", model)
        monkeypatch.setattr(script, "time_steps", lambda step: next(samples))
        arguments = ["time_decode.py", str(folder), str(calibration), str(out)]
        monkeypatch.setattr("sys.argv", arguments)
        in_4_bits = Dense()
        in_4_bits.fmt = "int4"
        script.main({"one": in_4_bits, "two": Dense()}, "cpu")
        return json.loads(out.read_text(encoding="utf-8"))

    start.out = out
    return start


def test_a_run_writes_every_case_beside_its_prediction(start):
    record = start()
    timings = record["timings"]
    assert [(t["path"], t["batch"]) for t in timings] == [
        (name, batch) for name in ("one", "two") for batch in BATCHES
    ]
    first, last = timings[0], timings[-1]
    assert first["tokens_per_second"] == pytest.approx(1 / 3e-3)
    assert last["tokens_per_second"] == pytest.approx(16 / 5e-3)
    assert first["launched_seconds"] == [1e-3] * 3
    # The bytes of a step in 4 bits at batch 1 are on the model page.
    assert first["predicted_seconds"] == pytest.approx(1e-5 + 1091272704e-12)
    assert first["measured_over_predicted"] == pytest.approx(3e-3 / (1e-5 + 1091272704e-12))
    assert [t["launches_exceed_prediction"] for t in timings] == [False] * 9 + [True]


def test_a_run_compares_each_step_with_the_one_in_16_bits(start):
    savings = start()["savings"]
    assert [(s["path"], s["batch"]) for s in savings] == [("one", batch) for batch in BATCHES]
    assert all(s["saved_seconds"] == pytest.approx(2e-3) for s in savings)
    assert all(s["predicted_saved_seconds"] == pytest.approx(2365587456e-12) for s in savings)
    assert savings[0]["measured_over_predicted"] == pytest.approx(2e-3 / 2365587456e-12)
    assert [s["launches_exceed_prediction"] for s in savings] == [False] * 4 + [True]


def test_a_run_names_where_it_came_from(start, script):
    record = start()
    assert record["commit"] == "answer to rev-parse"
    assert record["calibration_commit"] == "answer to log"
    assert record["model_sha256"] == script.MODEL
    assert [q["path"] for q in record["gpu_query_after_path"]] == ["one", "two"]


def test_a_run_that_cannot_be_traced_is_refused(start):
    with pytest.raises(SystemExit, match="tree must be clean"):
        start(changed=" M csrc/kernels.cu")
    with pytest.raises(SystemExit, match="config.json is not the file"):
        start(model={"config.json": "0" * 64})
    # A record from before the step predictions existed, or one without the last of them.
    for steps in (slice(0), slice(-1)):
        with pytest.raises(SystemExit, match="has no prediction for"):
            start(steps=steps)
    assert not start.out.exists()
