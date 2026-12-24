"""The ways to compute one linear layer that docs/model.md compares. Needs a CUDA card."""

from collections.abc import Callable
from typing import NamedTuple

import torch

from . import cuda_kernels, triton_kernels
from .quantize import GROUP, quantize_int4, quantize_int8


class Path(NamedTuple):
    fmt: str
    store: Callable  # from a dense float32 matrix on the card to the tuple of tensors a call reads
    call: Callable  # from bfloat16 activations and those tensors to the bfloat16 result


def store_for_torch_int4(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The layout of torch's own 4 bit kernel, which computes (u - 8) * scale + zero."""
    packed, scale, offset = quantize_int4(dense)
    even_column_high = (packed << 4) | (packed >> 4)
    zero = (offset.float() + 8 * scale.float()).to(torch.bfloat16)
    scale_and_zero = torch.stack((scale, zero), dim=-1).transpose(0, 1).contiguous()
    return torch._convert_weight_to_int4pack(even_column_high, 8), scale_and_zero


def torch_int4(x: torch.Tensor, packed: torch.Tensor, scale_and_zero: torch.Tensor):
    return torch._weight_int4pack_mm(x, packed, GROUP, scale_and_zero)


PATHS = {
    "int4 CUDA": Path("int4", quantize_int4, cuda_kernels.int4_linear),
    "int4 Triton": Path("int4", quantize_int4, triton_kernels.int4_linear),
    "int4 torch": Path("int4", store_for_torch_int4, torch_int4),
    "int8 CUDA": Path("int8", quantize_int8, cuda_kernels.int8_linear),
    "int8 Triton": Path("int8", quantize_int8, triton_kernels.int8_linear),
    "bf16 matmul": Path("bf16", lambda dense: (dense.to(torch.bfloat16),), lambda x, w: x @ w.T),
}
