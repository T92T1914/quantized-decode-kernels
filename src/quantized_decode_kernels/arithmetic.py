"""The least time that the arithmetic of the CUDA kernels takes, by the term of docs/model.md."""

from .banks import CLOCK, MULTIPROCESSORS, read_seconds
from .cost import BATCHES, SHAPES

# Results of one multiprocessor in a clock at compute capability 8.9, from the table cited there.
FLOAT_RATE = 128  # add, multiply and multiply add in float32
INTEGER_RATE = 64  # shift, bitwise operation, and conversion from a 32 bit integer to float32
# What csrc/kernels.cu does to turn one weight into float32, as shifts and masks, and conversions.
# The first of eight 4 bit weights needs no shift and the last no mask. The first of four 8 bit
# weights needs no shift, and a conversion reads its sign. Its rate is not in the table and is
# taken to be the same.
REBUILD = {"int4": 2 * 7 / 8 + 1, "int8": 3 / 4 + 1}


def operations(fmt: str, rows: int, cols: int, batch: int) -> dict[str, float]:
    """The operations of a call on each of the two kinds of units.

    Two activations share a word. One is shifted out of it and one is masked, and each is then
    multiplied by its weight and added. Rebuilding a weight takes one multiplication.
    """
    weights = rows * cols
    return {"float": weights * (batch + 1), "integer": weights * (batch + REBUILD[fmt])}


def arithmetic_seconds(fmt: str, rows: int, cols: int, batch: int) -> float:
    """The time of the busier kind of units if every multiprocessor always keeps it full."""
    count = operations(fmt, rows, cols, batch)
    clocks = max(count["float"] / FLOAT_RATE, count["integer"] / INTEGER_RATE)
    return clocks / MULTIPROCESSORS / CLOCK


def table() -> str:
    """The predicted microseconds in docs/model.md, as Markdown."""
    lines = ["| Path | Rows by columns | " + " | ".join(f"Batch {b}" for b in BATCHES) + " |"]
    lines.append("|---|---|" + "---|" * len(BATCHES))
    for fmt in REBUILD:
        for rows, cols in SHAPES:
            seconds = (arithmetic_seconds(fmt, rows, cols, b) for b in BATCHES)
            times = " | ".join(f"{1e6 * s:.1f}" for s in seconds)
            lines.append(f"| `{fmt} CUDA` | {rows} by {cols} | {times} |")
    return "\n".join(lines)


def call_seconds(calibration: dict, fmt: str, rows: int, cols: int, batch: int, reads=False):
    """A call that takes the floor and then the longest of its bytes, its arithmetic and, with
    `reads`, the counted reads of banks.py."""
    case = {"format": fmt, "rows": rows, "cols": cols, "batch": batch}
    (bytes_only,) = [p["seconds"] for p in calibration["predicted"] if case.items() <= p.items()]
    floor = calibration["launch_floor_seconds"]
    others = [arithmetic_seconds(fmt, rows, cols, batch)]
    if reads:
        others.append(read_seconds(f"{fmt} CUDA", rows, cols, batch))
    return max(bytes_only, *(floor + seconds for seconds in others))


def prediction_table(calibration: dict) -> str:
    """The predicted microseconds of a call at batch 8 and 16 in docs/model.md, as Markdown."""
    heads = [f"Batch {b}{also}" for b in (8, 16) for also in ("", " with reads")]
    lines = ["| Path | Rows by columns | " + " | ".join(heads) + " |", "|" + "---|" * 6]
    for fmt in REBUILD:
        for shape in SHAPES:
            times = " | ".join(
                f"{1e6 * call_seconds(calibration, fmt, *shape, b, reads):.1f}"
                for b in (8, 16)
                for reads in (False, True)
            )
            lines.append(f"| `{fmt} CUDA` | {shape[0]} by {shape[1]} | {times} |")
    return "\n".join(lines)
