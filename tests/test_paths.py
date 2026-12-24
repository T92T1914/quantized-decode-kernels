"""The compared paths on the card. Skipped where torch sees no CUDA card."""

import importlib
import itertools

import pytest
import torch

from quantized_decode_kernels.cost import BATCHES, FORMATS, SHAPES
from quantized_decode_kernels.quantize import GROUP

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA card", allow_module_level=True)

from quantized_decode_kernels import cuda_kernels, sources  # noqa: E402
from quantized_decode_kernels.paths import PATHS  # noqa: E402


def exact_weights(rows, cols):
    """Weights that the 4 bit format and bfloat16 both hold exactly, so every path must agree."""
    g = torch.Generator().manual_seed(rows + cols)
    groups = cols // GROUP
    codes = torch.randint(0, 16, (rows, groups, GROUP), generator=g)
    codes[..., 5], codes[..., 90] = 0, 15
    lowest = torch.randint(-12, 1, (rows, groups, 1), generator=g)
    step = 2.0 ** torch.randint(-9, -4, (rows, groups, 1), generator=g)
    return ((codes + lowest) * step).reshape(rows, cols)


@pytest.mark.parametrize("name", [name for name, path in PATHS.items() if path.fmt != "int8"])
@pytest.mark.parametrize("rows, cols", SHAPES)
def test_unit_vectors_return_the_weights(name, rows, cols):
    dense = exact_weights(rows, cols).cuda()
    path = PATHS[name]
    y = path.call(torch.eye(cols, dtype=torch.bfloat16, device="cuda"), *path.store(dense))
    assert y.dtype == torch.bfloat16
    assert torch.equal(y.T, dense.to(torch.bfloat16))


def test_the_timing_script_runs_every_case_on_the_card(time_kernels, monkeypatch):
    # Each operation runs twice. No clock is read, and the samples say whether the result is finite.
    def run_twice(operation):
        return [operation().isfinite().all().item() for _ in range(2)]

    monkeypatch.setattr(time_kernels, "timed", run_twice)
    monkeypatch.setattr(time_kernels, "SETTLE_SECONDS", 0)
    cases = itertools.product(FORMATS, SHAPES, BATCHES)
    record = {}
    predicted = {(fmt, *shape, batch): 1.0 for fmt, shape, batch in cases}
    time_kernels.time_everything(PATHS, predicted, record)
    assert len(record["timings"]) == len(PATHS) * len(SHAPES) * len(BATCHES)
    assert all(t["seconds"] == [True, True] for t in record["smallest_calls"] + record["timings"])


def test_a_library_built_from_other_sources_is_refused(monkeypatch):
    monkeypatch.setattr(sources, "sources_hash", lambda: "the hash of other sources")
    with pytest.raises(ImportError, match="was not built from csrc"):
        importlib.reload(cuda_kernels)
