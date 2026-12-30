"""Build the CUDA kernels into the package folder. Needs the packages of the cuda extra.

On Windows the compiler of Visual Studio Build Tools is found and set up by torch. Set CUDA_HOME to
use another CUDA toolkit, and TORCH_CUDA_ARCH_LIST to build for a card other than the RTX 4090.
"""

import os
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare_environment():
    """torch reads CUDA_HOME on import, so this runs before torch is imported."""
    if "CUDA_HOME" not in os.environ:
        # The NVIDIA packages on PyPI unpack into one folder with the layout of a toolkit.
        toolkit = metadata.distribution("nvidia-cuda-nvcc").locate_file("nvidia/cu13")
        os.environ["CUDA_HOME"] = str(toolkit)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    # The ninja package puts its program beside python, which is on the path only in an active
    # environment.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]


def main():
    prepare_environment()
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    sys.path.insert(0, str(ROOT / "src"))
    from quantized_decode_kernels.sources import sources_hash

    os.chdir(ROOT)
    setup(
        name="quantized-decode-kernels",
        ext_modules=[
            CUDAExtension(
                "quantized_decode_kernels._cuda",
                ["csrc/kernels.cu", "csrc/empty.cu", "csrc/ops.cpp", "csrc/step.cpp"],
                # A macro that starts with a letter needs no quotes on any command line.
                define_macros=[("QDK_SOURCES_HASH", "h" + sources_hash())],
            )
        ],
        cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
        script_args=["build_ext", "--build-temp", "build/cuda", "--build-lib", "src"],
    )


if __name__ == "__main__":
    main()
