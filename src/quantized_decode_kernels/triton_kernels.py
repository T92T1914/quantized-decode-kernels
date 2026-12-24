"""The Triton kernels of docs/kernels.md as PyTorch operators."""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from .quantize import GROUP, Int4Weight, Int8Weight

ROWS_PER_BLOCK = 8
LARGEST_TILE = 16
# The kernels compute positions in int32.
LARGEST_TENSOR = 2**31
# CUDA allows 65535 blocks along the direction that holds the tiles.
LARGEST_BATCH = 65535 * LARGEST_TILE


@triton.jit
def _int4_kernel(
    packed, scale, offset, x, y, rows, cols, batch,
    ROWS: tl.constexpr, TILE: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    vector = tl.program_id(1) * TILE + tl.arange(0, TILE)
    groups = cols // GROUP
    total = tl.zeros((ROWS, TILE), tl.float32)
    for group in range(groups):
        at = row[:, None] * (cols // 2) + group * (GROUP // 2) + tl.arange(0, GROUP // 2)[None, :]
        pairs = tl.load(packed + at, mask=row[:, None] < rows, other=0)
        codes = tl.interleave(pairs & 15, pairs >> 4).to(tl.float32)
        s = tl.load(scale + row * groups + group, mask=row < rows, other=0.0).to(tl.float32)
        b = tl.load(offset + row * groups + group, mask=row < rows, other=0.0).to(tl.float32)
        w = codes * s[:, None] + b[:, None]
        at = vector[:, None] * cols + group * GROUP + tl.arange(0, GROUP)[None, :]
        v = tl.load(x + at, mask=vector[:, None] < batch, other=0.0).to(tl.float32)
        # The default for float32 is TF32, which drops bits that docs/tolerance.md counts on.
        total += tl.dot(w, tl.trans(v), input_precision="ieee")
    at = vector[None, :] * rows + row[:, None]
    mask = (row[:, None] < rows) & (vector[None, :] < batch)
    tl.store(y + at, total.to(tl.bfloat16), mask=mask)


@triton.jit
def _int8_kernel(
    values, scale, x, y, rows, cols, batch,
    ROWS: tl.constexpr, TILE: tl.constexpr, STEP: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    vector = tl.program_id(1) * TILE + tl.arange(0, TILE)
    s = tl.load(scale + row, mask=row < rows, other=0.0).to(tl.float32)
    total = tl.zeros((ROWS, TILE), tl.float32)
    for first in range(0, cols, STEP):
        col = first + tl.arange(0, STEP)[None, :]
        mask = (row[:, None] < rows) & (col < cols)
        w = tl.load(values + row[:, None] * cols + col, mask=mask, other=0).to(tl.float32)
        mask = (vector[:, None] < batch) & (col < cols)
        v = tl.load(x + vector[:, None] * cols + col, mask=mask, other=0.0).to(tl.float32)
        total += tl.dot(w * s[:, None], tl.trans(v), input_precision="ieee")
    at = vector[None, :] * rows + row[:, None]
    mask = (row[:, None] < rows) & (vector[None, :] < batch)
    tl.store(y + at, total.to(tl.bfloat16), mask=mask)


def _tile_and_grid(batch: int, rows: int):
    """The smallest power of two that holds the batch, up to LARGEST_TILE, and the blocks to run."""
    tile = 1
    while tile < min(batch, LARGEST_TILE):
        tile *= 2
    return tile, (triton.cdiv(rows, ROWS_PER_BLOCK), triton.cdiv(batch, tile))


def _run_int4(x, packed, scale, offset, y):
    (batch, cols), rows = x.shape, packed.shape[0]
    tile, grid = _tile_and_grid(batch, rows)
    wrap_triton(_int4_kernel)[grid](
        packed.contiguous(), scale.contiguous(), offset.contiguous(), x.contiguous(), y,
        rows, cols, batch, ROWS=ROWS_PER_BLOCK, TILE=tile, GROUP=GROUP,
    )  # fmt: skip


def _run_int8(x, values, scale, y):
    (batch, cols), rows = x.shape, values.shape[0]
    tile, grid = _tile_and_grid(batch, rows)
    wrap_triton(_int8_kernel)[grid](
        values.contiguous(), scale.contiguous(), x.contiguous(), y,
        rows, cols, batch, ROWS=ROWS_PER_BLOCK, TILE=tile, STEP=GROUP,
    )  # fmt: skip


def _check_size(tensor: torch.Tensor, name: str):
    torch._check(tensor.numel() < LARGEST_TENSOR, lambda: f"{name} has 2**31 elements or more")


def _check(tensor: torch.Tensor, name: str, dim: int, dtype: torch.dtype, x: torch.Tensor):
    torch._check(tensor.dim() == dim, lambda: f"{name} must have {dim} dimensions")
    torch._check(tensor.dtype == dtype, lambda: f"{name} must be {dtype}, not {tensor.dtype}")
    torch._check(tensor.device.type == "cuda", lambda: f"{name} must be on a CUDA card")
    torch._check(tensor.device == x.device, lambda: f"{name} is on {tensor.device} and x is not")
    _check_size(tensor, name)


def _check_x(x: torch.Tensor):
    _check(x, "x", 2, torch.bfloat16, x)
    torch._check(x.shape[0] <= LARGEST_BATCH, lambda: f"x has more than {LARGEST_BATCH} vectors")
    # Triton runs a kernel on the current card, wherever its arguments are.
    current = torch.cuda.current_device()
    torch._check(x.device.index == current, lambda: f"x is on {x.device}, not on card {current}")


@triton_op("quantized_decode_kernels::int4_linear_triton", mutates_args={})
def int4_linear(
    x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    _check_x(x)
    _check(packed, "packed", 2, torch.uint8, x)
    _check(scale, "scale", 2, torch.bfloat16, x)
    _check(offset, "offset", 2, torch.bfloat16, x)
    (batch, cols), rows = x.shape, packed.shape[0]
    torch._check(packed.shape[1] * 2 == cols, lambda: "x and packed differ in columns")
    torch._check(scale.shape[1] * GROUP == cols, lambda: "x and scale differ in columns")
    torch._check(scale.shape[0] == rows, lambda: "scale and packed differ in rows")
    torch._check(offset.shape == scale.shape, lambda: "offset and scale differ in shape")
    y = x.new_empty(batch, rows)
    _check_size(y, "the result")
    if batch != 0 and rows != 0:
        _run_int4(x, packed, scale, offset, y)
    return y


@triton_op("quantized_decode_kernels::int8_linear_triton", mutates_args={})
def int8_linear(x: torch.Tensor, values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    _check_x(x)
    _check(values, "values", 2, torch.int8, x)
    _check(scale, "scale", 1, torch.bfloat16, x)
    (batch, cols), rows = x.shape, values.shape[0]
    torch._check(values.shape[1] == cols, lambda: "x and values differ in columns")
    torch._check(scale.shape[0] == rows, lambda: "scale and values differ in rows")
    y = x.new_empty(batch, rows)
    _check_size(y, "the result")
    if batch != 0 and rows != 0:
        _run_int8(x, values, scale, y)
    return y


def linear(x: torch.Tensor, weight: Int4Weight | Int8Weight) -> torch.Tensor:
    """x is (batch, cols) in bfloat16. The result is (batch, rows) in bfloat16. Inference only."""
    if isinstance(weight, Int4Weight):
        return int4_linear(x, *weight)
    return int8_linear(x, *weight)
