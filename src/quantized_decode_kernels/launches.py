"""The prediction for a decode step launched from C++, by the rule of docs/model.md."""

from statistics import median

from .cost import BATCHES
from .report import MISS

# The launches of one decode step, which tests/test_decoder_paths.py counts.
LAUNCHES = 580


def launch_seconds(record: dict, way: str) -> dict[tuple[str, int], float]:
    """The median time that a step of the small model took to launch, by path and batch size."""
    steps = [s for s in record["steps"] if s["way"] == way]
    return {(s["path"], s["batch"]): median(s["launched_seconds"]) for s in steps}


def unlike_the_chosen_model(record: dict, decode_record: dict) -> list[tuple[str, int]]:
    """The cases for which the small model does not stand, by the rule of docs/model.md.

    `decode_record` holds steps of the chosen model that were launched from Python.
    """
    small, cpp = launch_seconds(record, "Python"), launch_seconds(record, "C++")
    chosen = {
        (t["path"], t["batch"]): median(t["launched_seconds"]) for t in decode_record["timings"]
    }
    return [case for case in small if abs(small[case] - chosen[case]) > MISS * cpp[case]]


def predict_steps(record: dict, calibration: dict, formats: dict[str, str]) -> list[dict]:
    """A step takes the longer of its launches and its bytes. `formats` has the format of a path."""
    bytes_only = {(p["format"], p["batch"]): p["seconds"] for p in calibration["predicted_steps"]}
    return [
        {
            "path": path,
            "batch": batch,
            "launch_seconds": launch,
            "bytes_seconds": bytes_only[formats[path], batch],
            "seconds": max(launch, bytes_only[formats[path], batch]),
        }
        for (path, batch), launch in launch_seconds(record, "C++").items()
    ]


def step_prediction_table(rows: list[dict]) -> str:
    """The predicted milliseconds of each step as Markdown, with `l` where the launches decide."""
    lines = ["| Path | " + " | ".join(f"Batch {b}" for b in BATCHES) + " |"]
    lines.append("|" + "---|" * (len(BATCHES) + 1))
    for path in dict.fromkeys(r["path"] for r in rows):
        cells = {
            r["batch"]: f"{1e3 * r['seconds']:.2f}" + (" l" * (r["seconds"] > r["bytes_seconds"]))
            for r in rows
            if r["path"] == path
        }
        lines.append(f"| `{path}` | " + " | ".join(cells[b] for b in BATCHES) + " |")
    return "\n".join(lines)
