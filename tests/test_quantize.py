import pytest
import torch

from quantized_decode_kernels.quantize import (
    GROUP,
    dequantize,
    quantize_int4,
    quantize_int8,
    unpack_int4,
)
from quantized_decode_kernels.reference import BFLOAT16_UNIT, FLOAT32_UNIT


def matrices():
    g = torch.Generator().manual_seed(7)
    normal = torch.randn(6, 4 * GROUP, generator=g) * 0.02
    shifted = normal + 3.0  # a large offset and a narrow range
    special = normal.clone()
    special[0] = 0.0
    special[1] = 0.3  # every group constant
    special[2, 5] = 40.0  # one outlier
    return {"normal": normal, "shifted": shifted, "special": special}


@pytest.mark.parametrize("name", ["normal", "shifted", "special"])
def test_int4_round_trip_is_inside_the_derived_bound(name):
    w = matrices()[name]
    q = quantize_int4(w)
    groups = w.reshape(w.shape[0], -1, GROUP).double()
    low, high = groups.amin(-1), groups.amax(-1)
    size = low.abs() + (high - low)
    # The largest step a correct quantizer can store, from the weights and not from q.
    half = (high - low) / 15 * (1 + BFLOAT16_UNIT) / 2
    bound = torch.maximum(half, BFLOAT16_UNIT * size) + 8 * FLOAT32_UNIT * size
    error = (dequantize(q).double().reshape(groups.shape) - groups).abs()
    assert (error <= bound.unsqueeze(-1)).all()


@pytest.mark.parametrize("name", ["normal", "shifted", "special"])
def test_int8_round_trip_is_inside_the_derived_bound(name):
    w = matrices()[name]
    q = quantize_int8(w)
    peak = w.double().abs().amax(-1)
    half = peak / 127 * (1 + BFLOAT16_UNIT) / 2
    bound = torch.maximum(half, BFLOAT16_UNIT * peak) + 8 * FLOAT32_UNIT * peak
    assert ((dequantize(q).double() - w.double()).abs() <= bound.unsqueeze(-1)).all()


def test_int4_stores_the_even_column_in_the_low_nibble():
    w = torch.arange(GROUP, dtype=torch.float32).remainder(16).unsqueeze(0)
    q = quantize_int4(w)
    assert q.scale.item() == 1.0 and q.offset.item() == 0.0
    assert q.packed[0, :3].tolist() == [0x10, 0x32, 0x54]
    assert torch.equal(unpack_int4(q.packed).float(), w)
    assert torch.equal(dequantize(q), w)


def test_int8_uses_the_full_symmetric_range():
    w = torch.tensor([[-127.0, 0.0, 63.0, 127.0]])
    q = quantize_int8(w)
    assert q.scale.item() == 1.0
    assert q.values.tolist() == [[-127, 0, 63, 127]]


def test_storage_types_and_shapes():
    w = torch.zeros(3, 2 * GROUP)
    four, eight = quantize_int4(w), quantize_int8(w)
    assert four.packed.dtype == torch.uint8 and four.packed.shape == (3, GROUP)
    assert four.scale.dtype == four.offset.dtype == torch.bfloat16
    assert four.scale.shape == (3, 2)
    assert eight.values.dtype == torch.int8 and eight.scale.shape == (3,)


def test_int4_rejects_a_partial_group():
    with pytest.raises(ValueError):
        quantize_int4(torch.zeros(2, GROUP + 2))
