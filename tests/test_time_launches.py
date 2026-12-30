"""The script that times launches on a small model, and the prediction made from its record."""

import json
import sys
from pathlib import Path
from statistics import median

import pytest
import torch
from conftest import Dense, load_script

from quantized_decode_kernels.cost import BATCHES, DECODER_LAYERS
from quantized_decode_kernels.decoder import Cache, Decoder
from quantized_decode_kernels.launches import (
    LAUNCHES,
    predict_steps,
    step_prediction_table,
    unlike_the_chosen_model,
)


class In16Bits(Dense):
    """The path of the 16 bit baseline without a card."""

    def store(self, dense):
        return (dense.to(torch.bfloat16),)


@pytest.fixture
def script(monkeypatch):
    return load_script("time_launches", monkeypatch)


def test_the_small_model_is_a_checkpoint_that_the_decoder_reads(script, tmp_path):
    script.write_small_model(tmp_path)
    decoder = Decoder(tmp_path, In16Bits(), "cpu")
    assert decoder.config.layers == DECODER_LAYERS
    # The chosen model has heads of 64 numbers too.
    assert decoder.config.hidden // decoder.config.heads == 64
    tokens = torch.ones(2, 3, dtype=torch.long)
    assert decoder.scores(decoder(tokens, Cache(decoder, 2, 3))).isfinite().all()


def test_a_run_times_every_way_to_launch_and_the_empty_kernel(script, monkeypatch, tmp_path):
    out, calibration = tmp_path / "results" / "launches.json", tmp_path / "bandwidth.json"
    calibration.write_text(json.dumps({"protocol_commit": "protocol commit"}), encoding="utf-8")
    shared = sys.modules["time_kernels"]
    monkeypatch.setattr(shared, "command", lambda *a: "" if a[1] == "status" else a[1])
    monkeypatch.setattr(shared, "card_state", lambda: "card state")
    monkeypatch.setattr(script, "card_state", lambda: "card state")
    monkeypatch.setattr(shared.metadata, "version", lambda name: f"version of {name}")
    monkeypatch.setattr("sys.argv", ["time_launches.py", str(calibration), str(out)])
    monkeypatch.setattr(script, "DECODER_LAYERS", 1)
    launched = []

    def time_steps(step):
        step()
        launched.append(step)
        return [float(len(launched))], [len(launched) + 0.5]

    class Other:
        """Another way to launch the step, which says that it was used."""

        used = 0

        def __init__(self, decoder):
            self.decoder = decoder

        def next_token(self, tokens, cache):
            Other.used += 1
            return self.decoder.next_token(tokens, cache)

    nothing = []
    monkeypatch.setattr(script, "time_steps", time_steps)
    script.main(
        {"one": In16Bits(), "two": In16Bits()},
        lambda decoder, name: {"Python": decoder, "C++": Other(decoder)},
        lambda: nothing.append(1),
        "cpu",
    )
    record = json.loads(out.read_text(encoding="utf-8"))
    cases = [(p, b, w) for p in ("one", "two") for b in BATCHES for w in ("Python", "C++")]
    assert [(s["path"], s["batch"], s["way"]) for s in record["steps"]] == cases
    # Each path runs its ten cases once before the ten that are kept.
    assert [s["launched_seconds"] for s in record["steps"]] == [
        [float(n)] for first in (11, 31) for n in range(first, first + 10)
    ]
    assert Other.used == 2 * len(cases) // 2
    assert record["empty_launches"]["launched_seconds"] == [42.0] and len(nothing) == 2
    assert record["empty_launches"]["launches"] == LAUNCHES
    assert record["commit"] == "rev-parse" and record["calibration_commit"] == "log"


def test_a_step_takes_the_longer_of_its_launches_and_its_bytes():
    steps = [
        {"path": path, "batch": b, "way": way, "launched_seconds": [seconds, seconds, 9.0]}
        for path in ("a", "b")
        for b in BATCHES
        for way, seconds in (("Python", 8e-3), ("C++", 2e-3))
    ]
    calibration = {
        "predicted_steps": [
            {"format": fmt, "batch": b, "seconds": seconds}
            for fmt, seconds in (("int4", 1.25e-3), ("bf16", 4e-3))
            for b in BATCHES
        ]
    }
    rows = predict_steps({"steps": steps}, calibration, {"a": "int4", "b": "bf16"})
    assert [(r["path"], r["batch"]) for r in rows] == [(p, b) for p in ("a", "b") for b in BATCHES]
    assert {(r["path"], r["seconds"], r["launch_seconds"]) for r in rows} == {
        ("a", 2e-3, 2e-3),
        ("b", 4e-3, 2e-3),
    }
    assert step_prediction_table(rows).splitlines()[2:] == [
        "| `a` | " + " | ".join(["2.00 l"] * 5) + " |",
        "| `b` | " + " | ".join(["4.00"] * 5) + " |",
    ]


def test_the_small_model_stands_within_a_quarter_of_the_launches_from_cpp():
    # From C++ a step launches in 2 ms, so 0.4 ms more or less in Python is close enough.
    chosen = {"a": 8e-3, "b": 8.4e-3, "c": 7.6e-3, "d": 8.6e-3, "e": 7.4e-3}
    steps = [
        {"path": path, "batch": 1, "way": way, "launched_seconds": [seconds]}
        for path in chosen
        for way, seconds in (("Python", 8e-3), ("C++", 2e-3))
    ]
    timings = [{"path": p, "batch": 1, "launched_seconds": [s]} for p, s in chosen.items()]
    unlike = unlike_the_chosen_model({"steps": steps}, {"timings": timings})
    assert unlike == [("d", 1), ("e", 1)]


def test_the_protocol_gives_the_time_after_the_last_launch():
    root = Path(__file__).resolve().parents[1]
    page = (root / "docs" / "model.md").read_text(encoding="utf-8")
    decode = json.loads((root / "results" / "decode-20261224.json").read_text(encoding="utf-8"))
    names = ("int4 CUDA", "int8 CUDA", "int4 torch", "bf16 matmul")  # those of csrc/step.cpp
    left = [
        1e3 * (median(t["seconds"]) - median(t["launched_seconds"]))
        for t in decode["timings"]
        if t["path"] in names
    ]
    assert len(left) == 20
    assert f"that took {min(left):.1f} to {max(left):.1f} ms with the paths compared here" in page
    # Below this prediction the longest of them is more than a quarter of it.
    assert f"a prediction below {4 * round(max(left), 1):.1f} ms" in page


def test_the_protocol_says_how_short_a_launch_has_to_be_and_what_the_small_model_reads(script):
    root = Path(__file__).resolve().parents[1]
    page = (root / "docs" / "model.md").read_text(encoding="utf-8")
    calibration = json.loads((root / "results" / "bandwidth-20261224.json").read_text("utf-8"))
    first = {p["format"]: p["seconds"] for p in calibration["predicted_steps"] if p["batch"] == 1}
    limit = {fmt: 1e6 * seconds / LAUNCHES for fmt, seconds in first.items()}
    assert (
        f"less than {limit['bf16']:.1f} microseconds on average in 16 bits at batch 1, less than "
        f"{limit['int8']:.1f} in 8 bits and less than {limit['int4']:.1f} in 4 bits."
    ) in page
    hidden, inner = script.SMALL["hidden_size"], script.SMALL["intermediate_size"]
    weights = 2 * DECODER_LAYERS * (4 * hidden * hidden + 3 * hidden * inner)
    assert (
        f"reads {weights / 1e6:.0f} MB of layer weights in 16 bits, which takes "
        f"{1e3 * weights / calibration['bandwidth_bytes_per_second']:.2f} ms at `B`."
    ) in page
