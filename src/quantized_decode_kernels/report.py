"""Sets the timings of a record beside their predictions, by the rules of docs/model.md."""

from statistics import median

from .cost import BATCHES, SHAPES

MISS = 0.25
CALL = "cost of a call"
CARD = "work on the card"
LAUNCHES = "launches"
UNEXPLAINED = "not explained"
MARKS = {None: "", CALL: " c", CARD: " w", LAUNCHES: " l", UNEXPLAINED: " n"}
OTHER_CALIBRATION = "the predictions of the record are not those of this calibration"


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
            raise ValueError(OTHER_CALIBRATION)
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


def card_parts(parts: dict, cases: str = "card", seconds: str = "card_seconds") -> list[dict]:
    """The medians of a record of scripts/time_parts.py, for each case of the kernel timings.

    The work of a call is its time on the card beyond that of the smallest call of the path. The
    counted reads explain it if it lies within 25 percent of them. In a record of
    scripts/time_cached.py `cases` is "calls", and `seconds` is "finished_seconds" for the whole
    calls or "kernel_seconds" for the kernels alone.
    """
    smallest = {c["path"]: c for c in parts["smallest_calls"]}
    found = {}
    for t in parts[cases]:
        case = found.setdefault((t["path"], t["rows"], t["cols"], t["batch"]), {})
        least = median(smallest[t["path"]][seconds])
        case[t["weights"]] = median(t[seconds]) - least
        case["read"] = t.get("read_seconds")
    return [
        {
            **dict(zip(("path", "rows", "cols", "batch"), case, strict=True)),
            "smallest_call": median(smallest[case[0]]["finished_seconds"]),
            "settled": smallest[case[0]]["settled"],
            "from_memory": times["device memory"],
            "from_cache": times["cache"],
            "read": times["read"],
            "reads_explain": times["read"] and not is_miss(times["cache"], times["read"]),
        }
        for case, times in found.items()
    ]


def explain_with_parts(rows: list[dict], parts: list[dict], calibration: dict) -> list[dict]:
    """The rows of kernel_timings with the reasons that a later record of the parts gives.

    A call takes its cost and then the longer of two times, that of reading its bytes from device
    memory and that of its work on the card with cached weights. A miss that this does not fit
    stays unexplained. One that needs the work on the card to fit has a mark of its own.
    """
    floor = calibration["launch_floor_seconds"]
    case = ("path", "rows", "cols", "batch")
    measured_parts = {tuple(p[key] for key in case): p for p in parts}
    explained = []
    for r in rows:
        part = measured_parts[tuple(r[key] for key in case)]
        reading, call = r["predicted"] - floor, part["smallest_call"]
        fitted = call + max(part["from_cache"], reading)
        reason = None
        if is_miss(r["measured"], r["predicted"]):
            if not part["settled"] or is_miss(r["measured"], fitted):
                reason = UNEXPLAINED
            else:
                reason = CARD if is_miss(r["measured"], call + reading) else CALL
        explained.append({**r, "smallest_call": call, "from_parts": fitted, "reason": reason})
    return explained


def marks_of_both(rows: list[dict], others: list[dict]) -> list[dict]:
    """The rows of explain_with_parts. A miss keeps its reason if the other rows give the same."""
    return [
        r if r["reason"] == other["reason"] else {**r, "reason": UNEXPLAINED}
        for r, other in zip(rows, others, strict=True)
    ]


def fit_table(rows: list[dict], shapes=SHAPES) -> str:
    """The measured time over the time that the parts add up to, as Markdown.

    A miss of the prediction carries the mark of explain_with_parts.
    """
    head = ["Path", "Rows by columns", *(f"Batch {b}" for b in BATCHES)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cells = {}
    for r in rows:
        ratio = f"{r['measured'] / r['from_parts']:.2f}"
        cells[r["path"], r["rows"], r["cols"], r["batch"]] = ratio + MARKS[r["reason"]]
    for path in dict.fromkeys(r["path"] for r in rows):
        for height, width in shapes:
            row = " | ".join(cells[path, height, width, b] for b in BATCHES)
            lines.append(f"| `{path}` | {height} by {width} | {row} |")
    return "\n".join(lines)


def card_table(parts: list[dict], work="from_cache", over="read", shapes=SHAPES) -> str:
    """Microseconds of work on the card, with its ratio to another time of the part, as Markdown."""
    head = ["Path", "Rows by columns", *(f"Batch {b}" for b in BATCHES)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cells = {}
    for p in parts:
        ratio = f" ({p[work] / p[over]:.2f})" if p[over] else ""
        cells[p["path"], p["rows"], p["cols"], p["batch"]] = f"{1e6 * p[work]:.1f}{ratio}"
    for path in dict.fromkeys(p["path"] for p in parts):
        for rows, cols in shapes:
            row = " | ".join(cells[path, rows, cols, b] for b in BATCHES)
            lines.append(f"| `{path}` | {rows} by {cols} | {row} |")
    return "\n".join(lines)


def split_table(record: dict, parts: list[dict]) -> str:
    """Microseconds of the calls that were timed whole and in parts, as Markdown.

    The last column is the cost of a call and the work on the card, over the time of the whole call.
    """
    head = ["Path", "Weights in", "Launch", "Work on the card", "Whole call", "Sum of the parts"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    case = ("path", "rows", "cols", "batch")
    found = {tuple(p[key] for key in case): p for p in parts}
    for t in record["split_calls"]:
        part = found[tuple(t[key] for key in case)]
        work = part[{"device memory": "from_memory", "cache": "from_cache"}[t["weights"]]]
        launch, whole = median(t["launched_seconds"]), median(t["finished_seconds"])
        together = part["smallest_call"] + work
        times = " | ".join(f"{1e6 * s:.1f}" for s in (launch, work, whole, together))
        lines.append(f"| `{t['path']}` | {t['weights']} | {times} ({together / whole:.2f}) |")
    return "\n".join(lines)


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


def step_timings(record: dict, calibration: dict) -> list[dict]:
    """Each decode step with its medians, its prediction and, for a miss, the reason.

    A step waited for its launches if they alone took longer than its prediction and it ended
    within 25 percent of the time they took.
    """
    predictions = {(p["format"], p["batch"]): p["seconds"] for p in calibration["predicted_steps"]}
    rows = []
    for t in record["timings"]:
        measured, launched = median(t["seconds"]), median(t["launched_seconds"])
        predicted = t["predicted_seconds"]
        if predicted != predictions[t["format"], t["batch"]]:
            raise ValueError(OTHER_CALIBRATION)
        waited = launched > predicted and not is_miss(measured, launched)
        reason = None
        if is_miss(measured, predicted):
            reason = LAUNCHES if waited else UNEXPLAINED
        rows.append(
            {
                **{key: t[key] for key in ("path", "format", "batch")},
                "measured": measured,
                "predicted": predicted,
                "launched": launched,
                "waited_for_launches": waited,
                "reason": reason,
            }
        )
    return rows


def step_savings(steps: list[dict], calibration: dict) -> list[dict]:
    """The 16 bit step less the step of each other path, beside the predicted difference.

    Waiting for launches makes a step longer. It can explain a small saving only in the step with
    fewer bytes, and a large one only in the 16 bit step.
    """
    expected = {
        (p["format"], p["batch"]): p["saved_seconds"] for p in calibration["predicted_steps"]
    }
    baseline = {s["batch"]: s for s in steps if s["format"] == "bf16"}
    rows = []
    for s in steps:
        if s["format"] == "bf16":
            continue
        other = baseline[s["batch"]]
        saved, predicted = other["measured"] - s["measured"], expected[s["format"], s["batch"]]
        reason = None
        if is_miss(saved, predicted):
            longer = s if saved < predicted else other
            reason = LAUNCHES if longer["waited_for_launches"] else UNEXPLAINED
        rows.append(
            {
                **{key: s[key] for key in ("path", "format", "batch")},
                "measured": saved,
                "predicted": predicted,
                "reason": reason,
            }
        )
    return rows


def _by_batch(rows: list[dict], cell) -> str:
    """One line for each path and one column for each batch size, as Markdown."""
    head = ["Path", *(f"Batch {b}" for b in BATCHES)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cells = {(r["path"], r["batch"]): cell(r) for r in rows}
    for path in dict.fromkeys(r["path"] for r in rows):
        lines.append(f"| `{path}` | " + " | ".join(cells[path, b] for b in BATCHES) + " |")
    return "\n".join(lines)


def step_table(rows: list[dict]) -> str:
    """Milliseconds and the ratio to the prediction, for steps or savings. A miss has its mark."""

    def cell(r):
        ratio = r["measured"] / r["predicted"]
        return f"{1e3 * r['measured']:.2f} ({ratio:.2f}{MARKS[r['reason']]})"

    return _by_batch(rows, cell)


def launch_table(steps: list[dict]) -> str:
    """Milliseconds until the last call of a step was launched."""
    return _by_batch(steps, lambda r: f"{1e3 * r['launched']:.2f}")


def tokens_table(steps: list[dict]) -> str:
    """Tokens per second over all rows of the batch."""
    return _by_batch(steps, lambda r: f"{r['batch'] / r['measured']:,.0f}")


def ratio_points(kernels: list[dict], steps: list[dict]) -> dict:
    """The measured time over the predicted time of every kernel call and decode step, by path."""
    points = {}
    for kind, rows in (("calls", kernels), ("steps", steps)):
        for row in rows:
            entry = points.setdefault(row["path"], {"calls": [], "steps": []})
            entry[kind].append(row["measured"] / row["predicted"])
    return points
