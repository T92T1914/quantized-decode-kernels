import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def time_kernels(monkeypatch):
    """The module of scripts/time_kernels.py, which imports its neighbour measure_bandwidth.py."""
    monkeypatch.setattr(sys, "path", [str(SCRIPTS), *sys.path])
    spec = importlib.util.spec_from_file_location("time_kernels", SCRIPTS / "time_kernels.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script
