"""The decode step of decoder.py launched from C++ in one call. Needs the built CUDA library."""

import torch

from . import cuda_kernels  # noqa: F401  loads the operators
from .decoder import ATTENTION, MLP, NORMS, Cache, Decoder

# The paths of paths.py that csrc/step.cpp can call. Triton launches its kernels from Python.
NAMES = ("int4 CUDA", "int4 torch", "int8 CUDA", "bf16 matmul")


class CppStep:
    """Takes the place of a decoder for one more token. `name` is the path of the decoder."""

    def __init__(self, decoder: Decoder, name: str):
        self.name = name
        self.eps = decoder.config.norm_eps
        self.weights = [decoder.embedding, decoder.last_norm, decoder.cos, decoder.sin]
        for layer in decoder.layers:
            self.weights += [layer[norm] for norm in NORMS]
            self.weights += [tensor for matrix in ATTENTION + MLP for tensor in layer[matrix]]

    @torch.inference_mode()
    def next_token(self, tokens: torch.Tensor, cache: Cache) -> torch.Tensor:
        """The same as Decoder.next_token for a cache that holds a prompt. tokens is (batch, 1)."""
        token = torch.ops.quantized_decode_kernels.next_token.default(
            self.name, tokens, self.weights, cache.keys, cache.values, cache.used, self.eps
        )
        cache.used += 1
        return token


def empty_launches(launches: int) -> None:
    """Launch a kernel that does nothing `launches` times, without a wait for the card."""
    torch.ops.quantized_decode_kernels.empty_launches.default(launches)
