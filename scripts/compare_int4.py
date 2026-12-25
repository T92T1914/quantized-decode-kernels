"""Perplexity of the 4 bit format when other code fills it, on the text of docs/choices.md.

It takes the arguments of scripts/measure_perplexity.py. docs/perplexity.md says what is compared.
"""

import itertools
import sys
from collections.abc import Callable
from pathlib import Path as File
from typing import NamedTuple

import torch

ROOT = File(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import measure_perplexity  # noqa: E402

from quantized_decode_kernels.decoder import ATTENTION, MLP, Decoder  # noqa: E402
from quantized_decode_kernels.quantize import (  # noqa: E402
    GROUP,
    dequantize,
    fill_int4,
    groups_of,
)


# The parts of a group's range that `searched_range` cuts off at each end.
CUTS = [i / 40 for i in range(11)]


class Compared(NamedTuple):
    fmt: str
    load: Callable  # from the model folder and the device to what perplexity.score takes


def min_max(dense, stored=torch.bfloat16):
    """The 4 bit format by the rule of minimum and maximum, which this project used before HQQ."""
    groups = groups_of(dense)
    low, high = groups.amin(-1), groups.amax(-1)
    return fill_int4(dense, (high - low) / 15, low, stored)


def float32_scale(dense):
    """The weights of that rule when the scale and the offset are not rounded."""
    return dequantize(min_max(dense, stored=torch.float32))


def searched_range(dense):
    """The weights of the 4 bit format when each group takes the range of least squared error.

    The rule of minimum and maximum spans the whole group. A narrower range has smaller steps and
    moves the weights outside it to its ends.
    """
    groups = dense.float().reshape(-1, GROUP)
    low, high = groups.amin(-1, keepdim=True), groups.amax(-1, keepdim=True)
    best, least = groups, torch.full_like(low, torch.inf)
    for below, above in itertools.product(CUTS, CUTS):
        offset = (low + below * (high - low)).to(torch.bfloat16).float()
        step = ((1 - below - above) * (high - low) / 15).to(torch.bfloat16).float()
        codes = ((groups - offset) / torch.where(step > 0, step, 1.0)).round().clamp(0, 15)
        rebuilt = step * codes + offset
        error = (rebuilt - groups).square().sum(-1, keepdim=True)
        best = torch.where(error < least, rebuilt, best)
        least = torch.minimum(error, least)
    return best.reshape(dense.shape)


class InFloat32:
    """A path that multiplies by rebuilt weights in float32 and rounds once, like a kernel."""

    fmt = "int4"

    def __init__(self, rebuild):
        self.rebuild = rebuild

    def store(self, dense):
        return (self.rebuild(dense),)

    def call(self, x, dense):
        return (x.float() @ dense.T).to(x.dtype)


class OfTransformers:
    """The model of transformers in the type of its checkpoint, scored like the decoder.

    With an `algorithm`, torchao quantizes the 168 layers that the decoder replaces.
    """

    def __init__(self, folder, device, algorithm=None):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype="auto").to(device).eval()
        if algorithm:
            self.replace_layers(algorithm)

    def replace_layers(self, algorithm):
        from torchao.quantization import Int4WeightOnlyConfig, quantize_

        config = Int4WeightOnlyConfig(
            group_size=GROUP,
            int4_packing_format="tile_packed_to_4d",
            int4_choose_qparams_algorithm=algorithm,
            set_inductor_config=False,
        )
        quantize_(self.model, config, lambda module, name: name.endswith(ATTENTION + MLP))

    def __call__(self, tokens):
        return self.model.model(tokens, use_cache=False).last_hidden_state

    def scores(self, hidden):
        return self.model.lm_head(hidden)


COMPARED = {
    "int4 min max": Compared(
        "int4", lambda f, d: Decoder(f, InFloat32(lambda dense: dequantize(min_max(dense))), d)
    ),
    "int4 float32 scale": Compared("int4", lambda f, d: Decoder(f, InFloat32(float32_scale), d)),
    "int4 searched range": Compared("int4", lambda f, d: Decoder(f, InFloat32(searched_range), d)),
    "int4 torchao": Compared("int4", lambda f, d: OfTransformers(f, d, "tinygemm")),
    "int4 torchao HQQ": Compared("int4", lambda f, d: OfTransformers(f, d, "hqq")),
    "bf16 transformers": Compared("bf16", OfTransformers),
}


def load(folder, compared, device):
    return compared.load(folder, device)


def main():
    packages = ("torchao", "transformers")
    measure_perplexity.main(COMPARED, load=load, packages=packages, description=__doc__)


if __name__ == "__main__":
    main()
