import statistics

import pytest
import torch

from quantized_decode_kernels.quantize import (
    GROUP,
    dequantize,
    groups_of,
    hqq_offset,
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
    wide = normal * 250  # errors that the solver of HQQ leaves out in part
    checkpoint = normal.to(torch.bfloat16).float()  # the type that the weights of the model have
    return {
        "normal": normal,
        "shifted": shifted,
        "special": special,
        "wide": wide,
        "checkpoint": checkpoint,
    }


NAMES = list(matrices())


def published_offset(group):
    """The offset of HQQ for the numbers of one group, in the terms of its published code.

    That code multiplies by the inverse of the scale and moves a zero point among the integers.
    """
    low, high = min(group), max(group)
    if low == high:
        return low
    inverse = 15 / (high - low)
    zero, beta = float(round(-low * inverse)), 10.0
    for _ in range(20):
        moved = []
        for w in group:
            code = min(max(round(w * inverse + zero), 0), 15)
            error = w - (code - zero) / inverse
            size = max(abs(error) - abs(error) ** -0.3 / beta, 0.0) if error else 0.0
            moved.append(code - (w - (size if error > 0 else -size)) * inverse)
        zero, beta = statistics.fmean(moved), beta * 1.01
    return -zero / inverse


def published_offsets(w):
    groups = w.reshape(w.shape[0], -1, GROUP).tolist()
    return torch.tensor([[published_offset(g) for g in row] for row in groups]).double()


@pytest.mark.parametrize("name", NAMES)
def test_the_offset_of_a_group_is_that_of_the_published_solver(name):
    w = matrices()[name]
    groups = groups_of(w)
    low, high = groups.amin(-1), groups.amax(-1)
    scale = (high - low) / 15
    found, expected = hqq_offset(groups, low, scale).double(), published_offsets(w)
    assert ((found - expected).abs() <= 1e-4 * scale + 4 * FLOAT32_UNIT * low.abs()).all()
    assert torch.equal(quantize_int4(w).offset, found.to(torch.bfloat16))


def test_the_offset_of_a_group_does_not_depend_on_the_others():
    w = matrices()["wide"]
    # The solver of torchao ends early for this group alone, and its offset then differs.
    whole, alone = quantize_int4(w), quantize_int4(w[:1, GROUP : 2 * GROUP])
    assert torch.equal(alone.offset[0, 0], whole.offset[0, 1])


@pytest.mark.parametrize("name", NAMES)
def test_int4_round_trip_is_inside_the_derived_bound(name):
    w = matrices()[name]
    q = quantize_int4(w)
    groups = w.reshape(w.shape[0], -1, GROUP).double()
    low, high = groups.amin(-1), groups.amax(-1)
    # The test above holds this offset to the published solver.
    float32 = groups_of(w)
    low32, high32 = float32.amin(-1), float32.amax(-1)
    offset = hqq_offset(float32, low32, (high32 - low32) / 15).double()
    size = offset.abs() + (high - low)
    # The largest step a correct quantizer can store, from the weights and not from q.
    half = (high - low) / 15 * (1 + BFLOAT16_UNIT) / 2
    clipped = (offset - low).abs() + BFLOAT16_UNIT * size
    bound = torch.maximum(half, clipped) + 8 * FLOAT32_UNIT * size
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
