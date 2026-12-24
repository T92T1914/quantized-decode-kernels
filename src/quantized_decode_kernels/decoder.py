"""The decoder of the chosen model, with the product of its linear layers left to the caller.

It reads a checkpoint in the Llama layout and serves inference only. docs/decoder.md describes it.
"""

import json
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

ATTENTION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
NORMS = ("input_layernorm", "post_attention_layernorm")


class Config(NamedTuple):
    layers: int
    hidden: int
    heads: int
    positions: int
    rope_theta: float
    norm_eps: float


def read_config(folder: Path) -> Config:
    """The numbers of config.json. A setting that the decoder does not implement is refused."""
    c = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    # Files written since version 5 of transformers keep the rotary settings in one entry.
    rope = c.get("rope_parameters") or {"rope_type": "default", "rope_theta": c.get("rope_theta")}
    head_size = c["hidden_size"] // c["num_attention_heads"]
    implemented = {
        "model_type": c["model_type"] == "llama",
        "hidden_act": c["hidden_act"] == "silu",
        "attention_bias": not c["attention_bias"],
        "mlp_bias": not c.get("mlp_bias"),
        "tie_word_embeddings": c["tie_word_embeddings"],
        "num_key_value_heads": c["num_key_value_heads"] == c["num_attention_heads"],
        "head_dim": c.get("head_dim") in (None, head_size),
        "rope_scaling": not c.get("rope_scaling") and rope["rope_type"] == "default",
    }
    if refused := [name for name, holds in implemented.items() if not holds]:
        raise ValueError(f"the decoder does not implement this setting of {', '.join(refused)}")
    return Config(
        c["num_hidden_layers"],
        c["hidden_size"],
        c["num_attention_heads"],
        c["max_position_embeddings"],
        rope["rope_theta"],
        c["rms_norm_eps"],
    )


def rotary_table(config: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosines and the signed sines that `rotate` takes, with one row for each position."""
    size = config.hidden // config.heads
    rates = 1.0 / config.rope_theta ** (torch.arange(0, size, 2).float() / size)
    angles = torch.outer(torch.arange(config.positions).float(), rates)
    sin = angles.sin()
    return angles.cos().repeat(1, 2), torch.cat((-sin, sin), dim=-1)


def rotate(x: torch.Tensor, cos: torch.Tensor, signed_sin: torch.Tensor) -> torch.Tensor:
    """Turn each pair (x[i], x[i + half]) by the angle of its position."""
    return torch.addcmul(x * cos, x.roll(x.shape[-1] // 2, -1), signed_sin)


class Cache:
    """The keys and values of every layer, with room for `length` positions."""

    def __init__(self, decoder: "Decoder", batch: int, length: int):
        c = decoder.config
        shape = (c.layers, batch, c.heads, length, c.hidden // c.heads)
        self.keys = decoder.embedding.new_zeros(shape)
        self.values = decoder.embedding.new_zeros(shape)
        self.used = 0


class Decoder:
    """`path` has two functions. `store` turns a dense float32 matrix into the tensors that `call`
    reads, and `call` multiplies a matrix with one vector in each row by them.
    """

    def __init__(self, folder: Path, path, device: str = "cuda"):
        self.config = read_config(folder)
        self.path = path
        # Reading one tensor at a time keeps the checkpoint and the stored weights from being in
        # memory together.
        with safe_open(folder / "model.safetensors", framework="pt", device=device) as file:
            unused = set(file.keys())

            def take(name):
                unused.remove(f"model.{name}.weight")
                return file.get_tensor(f"model.{name}.weight")

            self.embedding, self.last_norm = take("embed_tokens"), take("norm")
            self.layers = [
                {name: take(f"layers.{i}.{name}") for name in NORMS}
                | {name: path.store(take(f"layers.{i}.{name}").float()) for name in ATTENTION + MLP}
                for i in range(self.config.layers)
            ]
        if unused:
            raise ValueError(f"the decoder does not use {sorted(unused)}")
        self.cos, self.sin = (t.to(self.embedding) for t in rotary_table(self.config))

    @torch.inference_mode()
    def __call__(self, tokens: torch.Tensor, cache: Cache | None = None) -> torch.Tensor:
        """tokens is (batch, length). The result is the last hidden state at each position."""
        first, length = cache.used if cache else 0, tokens.shape[1]
        room = min(self.config.positions, cache.keys.shape[3] if cache else self.config.positions)
        if first + length > room:
            raise ValueError(f"{first + length} positions do not fit into {room}")
        if first and length != 1:
            raise ValueError("a cache that holds tokens takes one more at a time")
        turn = self.cos[first : first + length], self.sin[first : first + length]
        x = F.embedding(tokens, self.embedding)
        for i, layer in enumerate(self.layers):
            x = x + self._attention(layer, self._norm(x, layer[NORMS[0]]), turn, cache, i)
            x = x + self._mlp(layer, self._norm(x, layer[NORMS[1]]))
        if cache:
            cache.used += length
        return self._norm(x, self.last_norm)

    @torch.inference_mode()
    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """The score of every token of the vocabulary. The output layer shares the embedding."""
        return hidden @ self.embedding.T

    def next_token(self, tokens: torch.Tensor, cache: Cache) -> torch.Tensor:
        """The token with the highest score after `tokens`, as (batch, 1)."""
        return self.scores(self(tokens, cache)[:, -1]).argmax(-1, keepdim=True)

    def _norm(self, x, weight):
        return F.rms_norm(x, weight.shape, weight, self.config.norm_eps)

    def _linear(self, layer, name, x):
        # Every position of every row of the batch is one vector to the path.
        return self.path.call(x.flatten(0, 1), *layer[name]).unflatten(0, x.shape[:2])

    def _attention(self, layer, x, turn, cache, i):
        q, k, v = (
            self._linear(layer, name, x).unflatten(-1, (self.config.heads, -1)).transpose(1, 2)
            for name in ATTENTION[:3]
        )
        q, k = rotate(q, *turn), rotate(k, *turn)
        if cache:
            end = cache.used + x.shape[1]
            cache.keys[i, :, :, cache.used : end] = k
            cache.values[i, :, :, cache.used : end] = v
            k, v = cache.keys[i, :, :, :end], cache.values[i, :, :, :end]
        # A single token may look at everything before it, so it needs no mask.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=x.shape[1] > 1)
        return self._linear(layer, ATTENTION[3], y.transpose(1, 2).flatten(2))

    def _mlp(self, layer, x):
        gate, up, down = MLP
        opened = F.silu(self._linear(layer, gate, x)) * self._linear(layer, up, x)
        return self._linear(layer, down, opened)
