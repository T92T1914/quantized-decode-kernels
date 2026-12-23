"""The bandwidth model of docs/model.md. It counts bytes and runs nothing."""

from .quantize import GROUP

FORMATS = ("int4", "int8", "bf16")
BATCHES = (1, 2, 4, 8, 16)
# (rows, cols) of the three linear layer shapes, and how many of each one decoder layer has.
SHAPES = {(2048, 2048): 4, (8192, 2048): 2, (2048, 8192): 1}
DECODER_LAYERS = 24


def weight_bytes(fmt: str, rows: int, cols: int) -> int:
    if fmt == "int4":
        return rows * cols // 2 + rows * (cols // GROUP) * 4
    if fmt == "int8":
        return rows * cols + rows * 2
    if fmt == "bf16":
        return rows * cols * 2
    raise ValueError(f"unknown format {fmt!r}")


def bytes_moved(fmt: str, rows: int, cols: int, batch: int) -> int:
    """Weights and scales read once, activations read once, output written once."""
    return weight_bytes(fmt, rows, cols) + 2 * batch * cols + 2 * batch * rows


def predict_seconds(moved: int, bandwidth: float, floor: float) -> float:
    """bandwidth is in bytes per second and floor is in seconds."""
    if bandwidth <= 0 or floor < 0:
        raise ValueError("bandwidth must be positive and the floor must not be negative")
    return floor + moved / bandwidth


def table() -> str:
    """The byte counts in docs/model.md, as Markdown."""
    head = "| Format | Rows by columns | " + " | ".join(f"Batch {b}" for b in BATCHES) + " |"
    lines = [head, "|---|---|" + "---|" * len(BATCHES)]
    for fmt in FORMATS:
        for rows, cols in SHAPES:
            counts = " | ".join(f"{bytes_moved(fmt, rows, cols, b):,}" for b in BATCHES)
            lines.append(f"| `{fmt}` | {rows} by {cols} | {counts} |")
    return "\n".join(lines)


def decode_step_bytes(fmt: str, batch: int) -> int:
    """All seven replaced layers in every decoder layer, for one decode step."""
    per_layer = sum(n * bytes_moved(fmt, r, c, batch) for (r, c), n in SHAPES.items())
    return DECODER_LAYERS * per_layer
