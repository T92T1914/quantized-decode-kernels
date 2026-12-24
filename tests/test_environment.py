"""The lock file and the project metadata must name the same versions."""

import re
import tomllib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def locked():
    lines = (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split("==", 1) for line in lines if "==" in line)


def declared(requirement):
    return re.search(r"==([0-9a-z.]+)", requirement).group(1)


def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_lock_pins_a_cuda_build_of_the_declared_torch():
    version, build = locked()["torch"].split("+")
    assert version == declared(project()["dependencies"][0])
    assert build.startswith("cu")


def test_lock_pins_the_declared_triton_windows():
    triton = project()["optional-dependencies"]["triton"][0]
    assert locked()["triton-windows"] == declared(triton)


def test_lock_pins_the_declared_cuda_compiler():
    compiler = dict(r.split("==") for r in project()["optional-dependencies"]["cuda"])
    assert compiler.items() <= locked().items()
    torch_build = locked()["torch"].split("+cu")[1]
    assert compiler["nvidia-cuda-nvcc"].replace(".", "").startswith(torch_build)


def test_installed_torch_is_the_declared_version():
    assert torch.__version__.split("+")[0] == declared(project()["dependencies"][0])


def test_lock_pins_the_declared_model_packages():
    dependencies, extras = project()["dependencies"], project()["optional-dependencies"]
    both = ("safetensors", "transformers")
    named = [r for r in dependencies + extras["test"] if r.startswith(both)]
    assert dict(r.split("==") for r in named).items() <= locked().items()
    assert len(named) == 2
