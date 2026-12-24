import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HIDDEN, INNER, LAYERS, VOCABULARY = 256, 512, 3, 300


class Dense:
    """A path of the decoder that keeps the weights as they are."""

    fmt = "bf16"

    def store(self, dense):
        return (dense,)

    def call(self, x, dense):
        return x @ dense.T


def load_script(name, monkeypatch):
    """The module of a script. The scripts import each other as neighbours."""
    monkeypatch.setattr(sys, "path", [str(SCRIPTS), *sys.path])
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def time_kernels(monkeypatch):
    return load_script("time_kernels", monkeypatch)


@pytest.fixture
def time_decode(monkeypatch):
    return load_script("time_decode", monkeypatch)


@pytest.fixture(scope="session")
def small_model():
    """A random model of transformers in float32, in the architecture of the chosen one."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(1)
    config = LlamaConfig(
        hidden_size=HIDDEN,
        intermediate_size=INNER,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=VOCABULARY,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        rope_theta=130000.0,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(config).eval()
    # The weights of a new normalization are all 1, which would hide a mix up of two of them.
    for name, weight in model.named_parameters():
        if "norm" in name:
            torch.nn.init.uniform_(weight, 0.5, 1.5)
    return model


@pytest.fixture
def folder(small_model, tmp_path, request):
    """The small model as a checkpoint, in float32 unless a test asks for another type."""
    dtype = getattr(request, "param", torch.float32)
    copy.deepcopy(small_model).to(dtype).save_pretrained(tmp_path / "model")
    return tmp_path / "model"


@pytest.fixture
def tokens():
    return torch.randint(0, VOCABULARY, (3, 20), generator=torch.Generator().manual_seed(2))
