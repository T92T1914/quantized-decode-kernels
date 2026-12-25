"""The count of bank accesses in docs/model.md."""

import re
from pathlib import Path

import pytest
import torch
from ptx import THREADS, loop_loads

from quantized_decode_kernels.banks import (
    CLOCK,
    LANES,
    MULTIPROCESSORS,
    bank_accesses,
    read_seconds,
    table,
)
from quantized_decode_kernels.cost import BATCHES
from quantized_decode_kernels.quantize import GROUP

DOC = (Path(__file__).resolve().parents[1] / "docs" / "model.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "stride, width, accesses",
    [
        (4, 4, 1),  # every lane its own bank
        (0, 4, 1),  # one word for all lanes
        (128, 4, 32),  # every lane a word of the same bank
        (8, 4, 2),
        (16, 16, 4),  # four groups of eight lanes without a conflict
        (0, 16, 4),
        (32, 16, 8),
        (64, 16, 16),
        (512, 16, 32),
        (8, 8, 2),  # two groups of sixteen lanes
        (2, 2, 1),
    ],
)
def test_accesses_of_a_load_counted_by_hand(stride, width, accesses):
    assert bank_accesses([lane * stride for lane in range(LANES)], width) == accesses


def test_only_lanes_of_the_same_group_can_conflict():
    # Lanes 0 to 7 read eight rows of 512 bytes in the first case and one row in the second.
    assert bank_accesses([512 * (lane % 8) for lane in range(LANES)], 16) == 32
    assert bank_accesses([512 * (lane // 8) for lane in range(LANES)], 16) == 4


def test_times_counted_by_hand():
    # 8192 rows are 64 for each multiprocessor. In 4 bits a row of 2048 takes two loads of weights
    # for each lane and four loads of activations with each, of 16 accesses, for 16 vectors.
    accesses = 64 * 2 * 4 * 16 * 16
    assert read_seconds("int4 CUDA", 8192, 2048, 16) == pytest.approx(accesses / CLOCK)
    assert read_seconds("int8 CUDA", 8192, 2048, 16) == pytest.approx(accesses / 2 / CLOCK)
    # 2048 rows are two blocks of four warps, and 2048 columns are 16 groups of 32 pairs.
    pairs = 2 * 4 * 16 * 32
    for path in ("int4 Triton", "int8 Triton"):
        times = [read_seconds(path, 2048, 2048, b) * CLOCK / pairs for b in BATCHES]
        assert times == pytest.approx([36, 24, 24, 36, 36])
    with pytest.raises(ValueError):
        read_seconds("int4 torch", 2048, 2048, 1)
    with pytest.raises(ValueError):
        read_seconds("int4 CUDA", 2048, 2048, 3)


def test_the_document_holds_the_predicted_times():
    assert table() in DOC


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("fmt", ["int4", "int8"])
def test_the_compiled_triton_code_reads_what_was_counted(fmt, batch):
    pytest.importorskip("triton")
    from quantized_decode_kernels import triton_kernels as kernels

    rows, cols = 64, 1024
    x, y = (torch.zeros(batch, n, dtype=torch.bfloat16, device="cuda") for n in (cols, rows))
    tile, grid = kernels._tile_and_grid(batch, rows)
    if fmt == "int4":
        packed = torch.zeros(rows, cols // 2, dtype=torch.uint8, device="cuda")
        scale = torch.zeros(rows, cols // GROUP, dtype=torch.bfloat16, device="cuda")
        kernel = kernels._int4_kernel[grid](
            packed, scale, scale, x, y, rows, cols, batch, ROWS=8, TILE=tile, GROUP=GROUP
        )
    else:
        values = torch.zeros(rows, cols, dtype=torch.int8, device="cuda")
        scale = torch.zeros(rows, dtype=torch.bfloat16, device="cuda")
        kernel = kernels._int8_kernel[grid](
            values, scale, x, y, rows, cols, batch, ROWS=8, TILE=tile, STEP=GROUP
        )
    ptx = kernel.asm["ptx"]
    whole = [int(n) for n in re.findall(r"\.param \.u32 \w+_param_(\d+)", ptx)]
    numbers = dict(zip(whole, (rows, cols, batch), strict=False))
    loads = loop_loads(ptx, numbers, "ld.shared.v4.b32")
    warps = [range(first, first + LANES) for first in range(0, THREADS, LANES)]
    accesses = [sum(bank_accesses([int(a[t]) for t in w], 16) for w in warps) for a in loads]
    # tl.dot reads 32 pairs of loads. The code has at most two more, which copy activations.
    assert 64 <= len(loads) <= 66
    counted = read_seconds(f"{fmt} Triton", rows, cols, batch) * CLOCK * MULTIPROCESSORS
    block = counted / (rows // 8) / (cols // GROUP)
    assert sum(accesses[-64:]) == pytest.approx(block)
