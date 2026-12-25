"""Counts the bank accesses of the loads in the kernels by the rule of docs/model.md."""

from collections import Counter

from .cost import BATCHES, SHAPES
from .quantize import GROUP

LANES = 32
BANKS = 32
WORD = 4  # bytes that one bank gives in one access
LOAD = 16  # bytes that a lane of these kernels loads at a time
ROWS_PER_BLOCK = 8
MULTIPROCESSORS = 128  # of an RTX 4090, from the source cited in docs/model.md
CLOCK = 2.865e9  # per second, as results/kernels-20261224.json shows it for the loaded card
COUNTED = ("int4 CUDA", "int4 Triton", "int8 CUDA", "int8 Triton")


def bank_accesses(addresses: list[int], width: int) -> int:
    """The accesses that serve one load of a warp. `addresses` holds the first byte of each lane.

    The lanes are served in groups of neighbours that ask for 128 bytes together. A group takes as
    many accesses as the busiest bank has different words to give.
    """
    size = min(LANES, BANKS * WORD // width)
    total = 0
    for first in range(0, LANES, size):
        group = addresses[first : first + size]
        words = {(a + k) // WORD for a in group for k in range(0, width, WORD)}
        total += max(Counter(word % BANKS for word in words).values())
    return total


def _cuda_accesses(fmt: str, rows: int, cols: int, batch: int) -> int:
    """The activation loads of csrc/kernels.cu. A warp computes one row."""
    weights = {"int4": 32, "int8": 16}[fmt]  # in one load of a lane
    # The activations of these weights follow each other, so the next lane starts this much later.
    stride = 2 * weights
    one = bank_accesses([lane * stride for lane in range(LANES)], LOAD)
    loads = cols // (weights * LANES) * (stride // LOAD) * batch
    return rows * loads * one


def _triton_accesses(rows: int, cols: int, batch: int) -> int:
    """The loads of tl.dot. All 128 threads of a block read 128 weights and 128 activations each.

    Both are float32 in shared memory, 512 bytes for a row of weights or for a vector.
    """
    vector = [lane % batch for lane in range(LANES)]
    row = [lane // batch % ROWS_PER_BLOCK for lane in range(LANES)]
    pair = sum(bank_accesses([4 * GROUP * i for i in part], LOAD) for part in (row, vector))
    warps = rows // ROWS_PER_BLOCK * 4
    return warps * (cols // GROUP) * (4 * GROUP // LOAD) * pair


def read_seconds(path: str, rows: int, cols: int, batch: int) -> float:
    """The time of the counted accesses, one in each clock of every multiprocessor."""
    if path not in COUNTED or batch not in BATCHES:
        raise ValueError(f"no count for {path!r} at batch {batch}")
    fmt, language = path.split()
    if language == "CUDA":
        accesses = _cuda_accesses(fmt, rows, cols, batch)
    else:
        accesses = _triton_accesses(rows, cols, batch)
    return accesses / MULTIPROCESSORS / CLOCK


def table() -> str:
    """The predicted microseconds in docs/model.md, as Markdown."""
    lines = ["| Path | Rows by columns | " + " | ".join(f"Batch {b}" for b in BATCHES) + " |"]
    lines.append("|---|---|" + "---|" * len(BATCHES))
    for path in COUNTED:
        for rows, cols in SHAPES:
            times = " | ".join(f"{1e6 * read_seconds(path, rows, cols, b):.1f}" for b in BATCHES)
            lines.append(f"| `{path}` | {rows} by {cols} | {times} |")
    return "\n".join(lines)
