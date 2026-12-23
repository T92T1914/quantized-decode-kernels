"""The float32 reference product and the tolerance a kernel is held to."""

import torch

from .quantize import Int4Weight, Int8Weight, dequantize

FLOAT32_UNIT = 2.0**-24
BFLOAT16_UNIT = 2.0**-8


def reference_linear(x: torch.Tensor, weight: Int4Weight | Int8Weight) -> torch.Tensor:
    """x is (batch, cols). The result is (batch, rows) in float32."""
    return x.float() @ dequantize(weight).T


def tolerance(x: torch.Tensor, weight: Int4Weight | Int8Weight) -> torch.Tensor:
    """Largest allowed |kernel - reference| for each output, from docs/tolerance.md."""
    dense = dequantize(weight)
    terms = dense.shape[1] + 2
    if terms * FLOAT32_UNIT >= 0.5:
        raise ValueError("the bound does not hold at this input size")
    gamma = terms * FLOAT32_UNIT / (1 - terms * FLOAT32_UNIT)
    magnitude = x.double().abs() @ dense.double().abs().T
    result = (x.double() @ dense.double().T).abs()
    return BFLOAT16_UNIT * result + 2 * gamma * (1 + BFLOAT16_UNIT) * magnitude
