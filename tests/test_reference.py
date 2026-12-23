import pytest
import torch

from quantized_decode_kernels.quantize import dequantize, quantize_int4, quantize_int8
from quantized_decode_kernels.reference import reference_linear, tolerance


def case(quantizer, batch, cols):
    g = torch.Generator().manual_seed(11)
    w = torch.randn(32, cols, generator=g) * 0.02
    x = torch.randn(batch, cols, generator=g).to(torch.bfloat16)
    return x, quantizer(w)


def sequential_float32(x, weight):
    """A second float32 evaluation that adds the terms one at a time."""
    dense, x = dequantize(weight), x.float()
    total = torch.zeros(x.shape[0], dense.shape[0])
    for j in range(dense.shape[1]):
        total += x[:, j : j + 1] * dense[:, j]
    return total.to(torch.bfloat16)


@pytest.mark.parametrize("quantizer", [quantize_int4, quantize_int8])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("cols", [2048, 8192])
def test_another_summation_order_stays_inside_the_tolerance(quantizer, batch, cols):
    x, q = case(quantizer, batch, cols)
    difference = (sequential_float32(x, q).double() - reference_linear(x, q).double()).abs()
    assert (difference <= tolerance(x, q)).all()


@pytest.mark.parametrize("quantizer", [quantize_int4, quantize_int8])
def test_the_tolerance_rejects_a_dropped_term(quantizer):
    x, q = case(quantizer, 4, 2048)
    short = x.clone()
    short[:, -64:] = 0
    wrong = reference_linear(short, q).to(torch.bfloat16)
    difference = (wrong.double() - reference_linear(x, q).double()).abs()
    assert (difference > tolerance(x, q)).float().mean() > 0.5
