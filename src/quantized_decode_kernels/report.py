"""Sets the kernel timings of a record beside their predictions, by the rules of docs/model.md."""

from statistics import median

from .cost import BATCHES

MISS = 0.25
CALL = "cost of a call"
UNEXPLAINED = "not explained"


def is_miss(measured: float, predicted: float) -> bool:
    return abs(measured / predicted - 1) > MISS


def kernel_timings(record: dict, calibration: dict) -> list[dict]:
    """Each case with its median, its prediction and, for a miss, the reason.

    A path may need longer for a call than the launch floor allows. The time of its smallest call
    shows how long, and a miss that disappears with that time in place of the floor is explained.
    """
    floor = calibration["launch_floor_seconds"]
    call = {c["path"]: median(c["seconds"]) for c in record["smallest_calls"]}
    rows = []
    for t in record["timings"]:
        measured, predicted = median(t["seconds"]), t["predicted_seconds"]
        with_own_call = predicted - floor + call[t["path"]]
        reason = None
        if is_miss(measured, predicted):
            reason = UNEXPLAINED if is_miss(measured, with_own_call) else CALL
        case = {key: t[key] for key in ("path", "rows", "cols", "batch")}
        rows.append({**case, "measured": measured, "predicted": predicted, "reason": reason})
    return rows


def kernel_table(rows: list[dict]) -> str:
    """Microseconds and the ratio to the prediction, as Markdown. A miss carries its mark."""
    marks = {None: "", CALL: " c", UNEXPLAINED: " n"}
    lines = ["| Path | Rows by columns | " + " | ".join(f"Batch {b}" for b in BATCHES) + " |"]
    lines.append("|---|---|" + "---|" * len(BATCHES))
    cells = {}
    for r in rows:
        ratio = r["measured"] / r["predicted"]
        cell = f"{1e6 * r['measured']:.1f} ({ratio:.2f}{marks[r['reason']]})"
        cells.setdefault((r["path"], r["rows"], r["cols"]), {})[r["batch"]] = cell
    for (path, height, width), by_batch in cells.items():
        row = " | ".join(by_batch[b] for b in BATCHES)
        lines.append(f"| `{path}` | {height} by {width} | {row} |")
    return "\n".join(lines)
