"""The 4 bit format filled by other code, on a small random model."""

import json
import sys
from functools import partial
from importlib import metadata

import pytest
import torch
from conftest import LAYERS, VOCABULARY, Dense, load_script

from quantized_decode_kernels import perplexity
from quantized_decode_kernels.decoder import ATTENTION, MLP, Decoder
from quantized_decode_kernels.quantize import (
    GROUP,
    dequantize,
    groups_of,
    hqq_offset,
    quantize_int4,
)

needs_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


@pytest.fixture
def script(monkeypatch):
    return load_script("compare_int4", monkeypatch)


@pytest.fixture
def text():
    return torch.randint(0, VOCABULARY, (45,), generator=torch.Generator().manual_seed(3))


def test_a_float32_scale_leaves_only_the_rounding_to_a_step(script):
    dense = torch.randn(3, 2 * GROUP, generator=torch.Generator().manual_seed(4))
    groups = dense.reshape(3, 2, GROUP)
    step = (groups.amax(-1) - groups.amin(-1)) / 15
    rebuilt = script.float32_scale(dense)
    error = (rebuilt - dense).reshape(3, 2, GROUP).abs().amax(-1)
    assert (error <= 0.5001 * step).all()
    # The minimum of a group is its offset, which float32 holds exactly.
    assert torch.equal(rebuilt.reshape(3, 2, GROUP).amin(-1), groups.amin(-1))


def test_a_searched_range_never_raises_the_squared_error_of_a_group(script, monkeypatch):
    dense = torch.randn(64, 2 * GROUP, generator=torch.Generator().manual_seed(4))
    dense[0, :GROUP] = 0.5
    full = dequantize(script.min_max(dense))

    def errors(rebuilt):
        return (rebuilt - dense).reshape(-1, GROUP).square().sum(-1)

    searched = script.searched_range(dense)
    assert (errors(searched) <= errors(full)).all()
    assert errors(searched).sum() < 0.95 * errors(full).sum()
    assert max(len(group.unique()) for group in searched.reshape(-1, GROUP)) <= 16
    # Without a cut it is the rule of minimum and maximum.
    monkeypatch.setattr(script, "CUTS", [0.0])
    assert torch.equal(script.searched_range(dense), full)


def test_the_rebuilt_weights_are_multiplied_in_float32_and_rounded_once(script):
    dense = torch.randn(3, GROUP, generator=torch.Generator().manual_seed(4))
    x = torch.randn(4, GROUP, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    path = script.InFloat32(lambda weights: 2 * weights)
    result = path.call(x, *path.store(dense))
    assert torch.equal(result, (x.float() @ (2 * dense).T).to(torch.bfloat16))


def test_the_model_of_transformers_scores_like_the_decoder(script, folder, text):
    compared = script.COMPARED["bf16 transformers"]
    score = perplexity.score(script.load(folder, compared, "cpu"), text, 8)
    expected = perplexity.score(Decoder(folder, Dense(), "cpu"), text, 8)
    assert score["predicted_tokens"] == expected["predicted_tokens"]
    assert score["perplexity"] == pytest.approx(expected["perplexity"], rel=1e-4)


def test_the_solver_of_torchao_finds_the_same_offsets_in_float32():
    primitives = pytest.importorskip("torchao.quantization.quant_primitives")
    # The steps are large enough for errors that the solver leaves out in part.
    dense = torch.randn(64, 8 * GROUP, generator=torch.Generator().manual_seed(4))
    dense = dense.to(torch.bfloat16).float()
    # On the CPU it computes in float32. It returns the value of the integer 8.
    _, step, middle, _ = primitives._choose_qparams_and_quantize_affine_hqq(
        dense, nbits=4, group_size=GROUP, compute_dtype=torch.float32, device="cpu"
    )
    expected = (middle - 8 * step).reshape(64, 8)
    groups = groups_of(dense)
    low = groups.amin(-1)
    scale = (groups.amax(-1) - low) / 15
    distance = (hqq_offset(groups, low, scale) - expected).abs() / scale
    # A first offset or a weight halfway between two steps may round either way.
    assert (distance < 1e-4).float().mean() > 0.98
    assert distance.max() < 1


def weights_of(model):
    """The weights that the replaced layers multiply by, from their products with unit vectors."""
    for i, layer in enumerate(model.model.layers):
        for name in ATTENTION + MLP:
            linear = layer.get_submodule(name)
            unit = torch.eye(linear.in_features, dtype=torch.bfloat16, device="cuda")
            with torch.inference_mode():
                yield (i, name), linear(unit).T.float()


@pytest.mark.parametrize("name", ["int4 torchao", "int4 torchao HQQ"])
@pytest.mark.parametrize("folder", [torch.bfloat16], indirect=True)
@needs_card
def test_torchao_fills_the_format_in_the_replaced_layers_only(script, folder, name, monkeypatch):
    module = pytest.importorskip(
        "torchao.quantization.quantize_.workflows.int4.int4_tile_packed_to_4d_tensor"
    )
    kind = module.Int4TilePackedTo4dTensor
    # On a CUDA card torchao runs the solver of HQQ in float16, which gives about 5 percent of the
    # groups another offset. The solver here uses float32, so torchao gets that type as well.
    from torchao.quantization import quant_primitives as primitives

    solver = partial(primitives.optimize_weights_proximal_legacy, dtype=torch.float32)
    choose = partial(primitives._choose_qparams_and_quantize_affine_hqq, optimize_weights=solver)
    monkeypatch.setattr(module, "_choose_qparams_and_quantize_affine_hqq", choose)

    given = dict(weights_of(script.OfTransformers(folder, "cuda").model))
    model = script.load(folder, script.COMPARED[name], "cuda").model
    packed = [place for place, weight in model.named_parameters() if isinstance(weight, kind)]
    assert len(packed) == LAYERS * len(ATTENTION + MLP)
    assert not any("lm_head" in place or "embed" in place for place in packed)
    for place, rebuilt in weights_of(model):
        groups, dense = rebuilt.reshape(-1, GROUP), given[place]
        # One group has at most 16 weights, as in the format, and stays close to what was given.
        assert max(len(group.unique()) for group in groups) <= 16
        rules = {"int4 torchao HQQ": quantize_int4, "int4 torchao": script.min_max}
        ours = rules.pop(name)(dense)
        (other,) = rules.values()
        step = ours.scale.float().reshape(-1, 1)
        error = (rebuilt - dense).reshape(-1, GROUP).abs() / step
        assert error.mean() < 0.3

        def same(filled):
            return ((rebuilt - dequantize(filled)).reshape(-1, GROUP).abs() < 0.1 * step).float()

        # Each choice of torchao is one rule here, and the two rules differ.
        assert same(ours).mean() > 0.95 > 0.9 > same(other(dense)).mean()


@pytest.mark.parametrize("folder", [torch.bfloat16], indirect=True)
@needs_card
def test_a_run_records_every_comparison(script, folder, text, monkeypatch, tmp_path):
    pytest.importorskip("torchao")
    shared = sys.modules["measure_perplexity"]
    monkeypatch.setattr(shared, "refuse_a_changed_tree", lambda: None)
    monkeypatch.setattr(shared.pins, "refuse_other_files", lambda *_: None)
    monkeypatch.setattr(shared, "read_tokens", lambda *_: text)
    out = tmp_path / "compared.json"
    monkeypatch.setattr("sys.argv", ["compare_int4.py", str(folder), str(tmp_path), str(out)])
    script.main()
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["torchao"] == metadata.version("torchao")
    assert record["transformers"] == metadata.version("transformers")
    assert [(s["path"], s["format"]) for s in record["scores"]] == [
        (name, compared.fmt) for name, compared in script.COMPARED.items()
    ]
    for scored, compared in zip(record["scores"], script.COMPARED.values(), strict=True):
        alone = perplexity.score(script.load(folder, compared, "cuda"), text.to("cuda"))
        assert scored == {"path": scored["path"], "format": compared.fmt, **alone}
    assert len({s["perplexity"] for s in record["scores"]}) == len(script.COMPARED)
