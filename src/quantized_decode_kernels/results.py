"""Results files that are written once, by a run that finished."""

import json
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def new_results_file(out: Path):
    """Yield a dict and write it to `out` as JSON at the end.

    A run that raises an error leaves no file. A process that is killed leaves an empty one.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    # The name is reserved before anything is measured, so a taken name cannot waste a run.
    with open(out, "x", encoding="utf-8") as file:
        try:
            record = {}
            yield record
            json.dump(record, file, indent=2)
            file.write("\n")
            file.flush()
        except BaseException:
            try:
                file.close()
            finally:
                out.unlink()
            raise
