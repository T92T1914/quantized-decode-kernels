"""The CUDA kernels of docs/kernels.md. Importing this module loads the built operators."""

import sys
from pathlib import Path

import torch

from .quantize import Int4Weight, Int8Weight
from .sources import sources_hash

LIBRARY = Path(__file__).with_name("_cuda.pyd" if sys.platform == "win32" else "_cuda.so")
if not LIBRARY.exists():
    raise ImportError(f"{LIBRARY} does not exist. Run: python scripts/build_cuda.py")
torch.ops.load_library(LIBRARY)
# Git ignores the library, so a clean tree does not show that it was built from these sources.
built_from = getattr(torch.ops.quantized_decode_kernels, "cuda_sources_hash", lambda: None)
if built_from() != sources_hash():
    raise ImportError(f"{LIBRARY} was not built from csrc. Run: python scripts/build_cuda.py")

int4_linear = torch.ops.quantized_decode_kernels.int4_linear_cuda.default
int8_linear = torch.ops.quantized_decode_kernels.int8_linear_cuda.default


def linear(x: torch.Tensor, weight: Int4Weight | Int8Weight) -> torch.Tensor:
    """x is (batch, cols) in bfloat16. The result is (batch, rows) in bfloat16. Inference only."""
    if isinstance(weight, Int4Weight):
        return int4_linear(x, *weight)
    return int8_linear(x, *weight)
