import importlib.util
import itertools
from pathlib import Path

import pytest
import torch

from quantized_decode_kernels.cost import (
    BATCHES,
    CACHE_BYTES,
    FORMATS,
    SHAPES,
    bytes_moved,
    copies_to_time,
    copies_table,
    decode_step_bytes,
    predict_seconds,
    step_table,
    table,
    weight_bytes,
    whole_step_bytes,
)
from quantized_decode_kernels.quantize import quantize_int4, quantize_int8

DOC = (Path(__file__).resolve().parents[1] / "docs" / "model.md").read_text(encoding="utf-8")


def test_bytes_for_a_layer_counted_by_hand():
    # 256 by 512, batch 3: activations are 2*3*512 in and 2*3*256 out.
    activations = 3072 + 1536
    assert bytes_moved("int4", 256, 512, 3) == 65536 + 256 * 4 * 4 + activations
    assert bytes_moved("int8", 256, 512, 3) == 131072 + 512 + activations
    assert bytes_moved("bf16", 256, 512, 3) == 262144 + activations


def stored_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


@pytest.mark.parametrize("fmt, quantizer", [("int4", quantize_int4), ("int8", quantize_int8)])
def test_weight_bytes_match_what_the_quantizer_stores(fmt, quantizer):
    stored = stored_bytes(quantizer(torch.zeros(64, 256)))
    assert bytes_moved(fmt, 64, 256, 1) == stored + 2 * 256 + 2 * 64


def test_predicted_seconds():
    assert predict_seconds(2_000_000, 1e9, 5e-6) == pytest.approx(0.002005)
    with pytest.raises(ValueError):
        predict_seconds(1, 0.0, 0.0)


def test_the_document_holds_the_table_the_code_computes():
    assert table() in DOC
    for fmt in FORMATS:
        assert f"{decode_step_bytes(fmt, 1):,}" in DOC


def test_the_bytes_of_a_whole_step_counted_by_hand():
    # The output layer has 49152 rows of 2048 weights in 2 bytes. Each of 163 cached tokens has a
    # key and a value of 2048 numbers in 2 bytes, in each of 24 layers.
    output_layer = 49152 * 2048 * 2
    cached = 163 * 24 * 2 * 2048 * 2
    assert whole_step_bytes("int4", 1) == 857899008 + output_layer + cached
    replaced = decode_step_bytes("bf16", 16)
    assert whole_step_bytes("bf16", 16) == replaced + output_layer + 16 * cached
    assert f"{output_layer:,} bytes of the output layer and {cached // 163:,} bytes" in DOC


def test_the_document_holds_the_steps_the_code_computes():
    assert step_table() in DOC


@pytest.mark.parametrize("fmt, stated", [("int4", "2,365,587,456"), ("int8", "1,609,334,784")])
def test_the_document_holds_the_bytes_that_a_step_saves(fmt, stated):
    assert f"{stated} bytes less with `{fmt}`" in DOC
    for batch in BATCHES:
        assert f"{whole_step_bytes('bf16', batch) - whole_step_bytes(fmt, batch):,}" == stated


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("rows, cols", SHAPES)
def test_the_other_copies_hold_four_times_the_cache(fmt, rows, cols):
    # Every other copy is read between two reads of the same one.
    between = (copies_to_time(fmt, rows, cols) - 1) * weight_bytes(fmt, rows, cols)
    assert CACHE_BYTES == 73728 * 1024
    assert between >= 4 * CACHE_BYTES


def test_the_document_holds_the_copies_the_code_computes():
    assert copies_table() in DOC


def test_the_protocol_predicts_every_case():
    path = Path(__file__).resolve().parents[1] / "scripts" / "measure_bandwidth.py"
    spec = importlib.util.spec_from_file_location("measure_bandwidth", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    rows = protocol.predictions(1e9, 1e-5)
    keys = {(r["format"], r["rows"], r["cols"], r["batch"]) for r in rows}
    assert len(rows) == len(keys) == 45
    assert keys == set(itertools.product(FORMATS, [2048, 8192], [2048, 8192], BATCHES)) - {
        (f, 8192, 8192, b) for f in FORMATS for b in BATCHES
    }
    for row in rows:
        moved = bytes_moved(row["format"], row["rows"], row["cols"], row["batch"])
        assert row["seconds"] == pytest.approx(1e-5 + moved / 1e9)
    steps = protocol.step_predictions(1e9, 1e-5)
    assert [(s["format"], s["batch"]) for s in steps] == list(itertools.product(FORMATS, BATCHES))
    # Both numbers by hand, from the bytes of `int4` at batch 1 on the page.
    assert steps[0]["seconds"] == pytest.approx(1e-5 + 1.091272704)
    assert steps[0]["saved_seconds"] == pytest.approx(2.365587456)
    copy = 2 * protocol.COPY_BYTES / 1e9 + 1e-5
    assert protocol.bandwidth_from(copy, 1e-5) == pytest.approx(1e9)
    with pytest.raises(ValueError):
        protocol.bandwidth_from(1e-5, 1e-5)
