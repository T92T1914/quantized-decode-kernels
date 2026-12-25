"""Reference quantizers for the two weight formats in docs/choices.md."""

from typing import NamedTuple

import torch

GROUP = 128


class Int4Weight(NamedTuple):
    packed: torch.Tensor  # uint8, (rows, cols // 2), even column in the low nibble
    scale: torch.Tensor  # (rows, cols // GROUP), bfloat16 in the format
    offset: torch.Tensor  # (rows, cols // GROUP), bfloat16 in the format


class Int8Weight(NamedTuple):
    values: torch.Tensor  # int8, (rows, cols)
    scale: torch.Tensor  # bfloat16, (rows,)


def quantize_int4(weight: torch.Tensor, stored: torch.dtype = torch.bfloat16) -> Int4Weight:
    """`stored` is the type of the scale and the offset. The kernels need the format's bfloat16."""
    rows, cols = weight.shape
    if cols % GROUP:
        raise ValueError(f"the input size {cols} is not a multiple of {GROUP}")
    groups = weight.float().reshape(rows, cols // GROUP, GROUP)
    low, high = groups.amin(-1), groups.amax(-1)
    offset = low.to(stored)
    scale = ((high - low) / 15).to(stored)
    step = scale.float().unsqueeze(-1)
    steps = (groups - offset.float().unsqueeze(-1)) / torch.where(step > 0, step, 1.0)
    codes = torch.where(step > 0, steps.round().clamp(0, 15), 0.0)
    codes = codes.to(torch.uint8).reshape(rows, cols)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return Int4Weight(packed, scale, offset)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def quantize_int8(weight: torch.Tensor) -> Int8Weight:
    values = weight.float()
    scale = (values.abs().amax(-1) / 127).to(torch.bfloat16)
    step = scale.float().unsqueeze(-1)
    steps = values / torch.where(step > 0, step, 1.0)
    codes = torch.where(step > 0, steps.round().clamp(-127, 127), 0.0)
    return Int8Weight(codes.to(torch.int8), scale)


def dequantize(weight: Int4Weight | Int8Weight) -> torch.Tensor:
    """Return the float32 matrix that the stored integers and scales stand for."""
    if isinstance(weight, Int8Weight):
        return weight.values.float() * weight.scale.float().unsqueeze(-1)
    codes = unpack_int4(weight.packed).float()
    rows, cols = codes.shape
    codes = codes.reshape(rows, cols // GROUP, GROUP)
    dense = codes * weight.scale.float().unsqueeze(-1) + weight.offset.float().unsqueeze(-1)
    return dense.reshape(rows, cols)
