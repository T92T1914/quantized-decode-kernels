"""The bandwidth model of docs/model.md. It counts bytes and runs nothing."""

from .quantize import GROUP

FORMATS = ("int4", "int8", "bf16")
BATCHES = (1, 2, 4, 8, 16)
# (rows, cols) of the three linear layer shapes, and how many of each one decoder layer has.
SHAPES = {(2048, 2048): 4, (8192, 2048): 2, (2048, 8192): 1}
DECODER_LAYERS = 24
HIDDEN = 2048
VOCABULARY = 49152
# Tokens in the cache at the middle sample of scripts/time_decode.py.
CACHED_TOKENS = 163
# The L2 cache of an RTX 4090, from the source cited in docs/model.md.
CACHE_BYTES = 73728 * 1024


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


def copies_to_time(fmt: str, rows: int, cols: int) -> int:
    """Copies of a layer's weights that a timing reads in turn. The others hold 4 caches or more."""
    others = -(-4 * CACHE_BYTES // weight_bytes(fmt, rows, cols))
    return 1 + others


def copies_table() -> str:
    """The numbers of copies in docs/model.md, as Markdown."""
    lines = ["| Format | Rows by columns | Bytes of one copy | Copies |", "|---|---|---|---|"]
    for fmt in FORMATS:
        for rows, cols in SHAPES:
            size, copies = weight_bytes(fmt, rows, cols), copies_to_time(fmt, rows, cols)
            lines.append(f"| `{fmt}` | {rows} by {cols} | {size:,} | {copies} |")
    return "\n".join(lines)


def decode_step_bytes(fmt: str, batch: int) -> int:
    """All seven replaced layers in every decoder layer, for one decode step."""
    per_layer = sum(n * bytes_moved(fmt, r, c, batch) for (r, c), n in SHAPES.items())
    return DECODER_LAYERS * per_layer


def whole_step_bytes(fmt: str, batch: int) -> int:
    """The replaced layers, the output layer and the cached keys and values of one decode step."""
    output_layer = 2 * HIDDEN * VOCABULARY
    cached = DECODER_LAYERS * batch * CACHED_TOKENS * 2 * 2 * HIDDEN
    return decode_step_bytes(fmt, batch) + output_layer + cached


def step_table() -> str:
    """The byte counts of a whole step in docs/model.md, as Markdown."""
    lines = ["| Format | " + " | ".join(f"Batch {b}" for b in BATCHES) + " |"]
    lines.append("|---|" + "---|" * len(BATCHES))
    for fmt in FORMATS:
        counts = " | ".join(f"{whole_step_bytes(fmt, b):,}" for b in BATCHES)
        lines.append(f"| `{fmt}` | {counts} |")
    return "\n".join(lines)
