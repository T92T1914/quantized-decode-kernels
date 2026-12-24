"""Sets the kernel timings of a record beside their predictions, by the rules of docs/model.md."""

from statistics import median

from .cost import BATCHES

MISS = 0.25
CALL = "cost of a call"
UNEXPLAINED = "not explained"
MARKS = {None: "", CALL: " c", UNEXPLAINED: " n"}


def is_miss(measured: float, predicted: float) -> bool:
    return abs(measured / predicted - 1) > MISS


def kernel_timings(record: dict, calibration: dict) -> list[dict]:
    """Each case with its median, its prediction and, for a miss, the reason.

    A path may need longer for a call than the launch floor allows. The time of its smallest call
    shows how long, and a miss that disappears with that time in place of the floor is explained.
    """
    floor = calibration["launch_floor_seconds"]
    case = ("format", "rows", "cols", "batch")
    predictions = {tuple(p[key] for key in case): p["seconds"] for p in calibration["predicted"]}
    call = {c["path"]: median(c["seconds"]) for c in record["smallest_calls"]}
    rows = []
    for t in record["timings"]:
        measured, predicted = median(t["seconds"]), t["predicted_seconds"]
        if predicted != predictions[tuple(t[key] for key in case)]:
            raise ValueError("the predictions of the record are not those of this calibration")
        own_call = call[t["path"]]
        reason = None
        if is_miss(measured, predicted):
            reason = UNEXPLAINED if is_miss(measured, predicted - floor + own_call) else CALL
        rows.append(
            {
                **{key: t[key] for key in ("path", *case)},
                "measured": measured,
                "predicted": predicted,
                "smallest_call": own_call,
                "reason": reason,
            }
        )
    return rows


def kernel_table(rows: list[dict]) -> str:
    """Microseconds and the ratio to the prediction, as Markdown. A miss carries its mark."""
    head = ["Path", "Rows by columns", "Smallest call", *(f"Batch {b}" for b in BATCHES)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    layers = {}
    for r in rows:
        ratio = r["measured"] / r["predicted"]
        cell = f"{1e6 * r['measured']:.1f} ({ratio:.2f}{MARKS[r['reason']]})"
        layer = r["path"], r["rows"], r["cols"], r["smallest_call"]
        layers.setdefault(layer, {})[r["batch"]] = cell
    for (path, height, width, call), cells in layers.items():
        timings = " | ".join(cells[batch] for batch in BATCHES)
        lines.append(f"| `{path}` | {height} by {width} | {1e6 * call:.1f} | {timings} |")
    return "\n".join(lines)
