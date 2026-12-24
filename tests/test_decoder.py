"""The decoder against transformers, on a small random model and without a card."""

import json

import pytest
import torch

from conftest import HIDDEN, INNER, LAYERS, Dense

from quantized_decode_kernels.cost import SHAPES
from quantized_decode_kernels.decoder import Cache, Decoder


def edit_config(folder, **changes):
    file = folder / "config.json"
    config = json.loads(file.read_text(encoding="utf-8")) | changes
    file.write_text(json.dumps(config), encoding="utf-8")


def close(a, b):
    return torch.allclose(a, b, rtol=0, atol=1e-5 * b.abs().max().item())


@torch.inference_mode()
def test_the_scores_are_those_of_transformers(small_model, folder, tokens):
    decoder = Decoder(folder, Dense(), "cpu")
    assert close(decoder.scores(decoder(tokens)), small_model(input_ids=tokens).logits)


def test_a_config_file_from_before_version_5_reads_the_same(folder):
    expected = Decoder(folder, Dense(), "cpu").config
    edit_config(folder, rope_parameters=None, rope_theta=130000, rope_scaling=None)
    assert Decoder(folder, Dense(), "cpu").config == expected
    assert expected.rope_theta == 130000


def test_one_token_at_a_time_gives_the_same_scores(folder, tokens):
    decoder = Decoder(folder, Dense(), "cpu")
    cache = Cache(decoder, 3, 20)
    steps = [decoder(tokens[:, :15], cache)]
    steps += [decoder(tokens[:, i : i + 1], cache) for i in range(15, 20)]
    assert cache.used == 20
    assert close(torch.cat(steps, dim=1), decoder(tokens))


def test_next_token_has_the_highest_score(folder, tokens):
    decoder = Decoder(folder, Dense(), "cpu")
    best = decoder.scores(decoder(tokens))[:, -1].argmax(-1)
    assert torch.equal(decoder.next_token(tokens, Cache(decoder, 3, 20)), best[:, None])


def test_a_step_multiplies_by_the_layers_that_the_model_page_counts(folder, tokens):
    class Counting(Dense):
        shapes = []

        def call(self, x, dense):
            self.shapes.append(tuple(dense.shape))
            return super().call(x, dense)

    path = Counting()
    decoder = Decoder(folder, path, "cpu")
    decoder.next_token(tokens[:, :1], Cache(decoder, 3, 1))
    # The same places in the tuples of cost.SHAPES, with the sizes of the small model.
    small = {2048: HIDDEN, 8192: INNER}
    expected = {(small[r], small[c]): n * LAYERS for (r, c), n in SHAPES.items()}
    assert {shape: path.shapes.count(shape) for shape in path.shapes} == expected


@pytest.mark.parametrize(
    "setting, value",
    [
        ("model_type", "mistral"),
        ("hidden_act", "gelu"),
        ("attention_bias", True),
        ("mlp_bias", True),
        ("tie_word_embeddings", False),
        ("num_key_value_heads", 2),
        ("head_dim", 32),
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
    ],
)
def test_a_setting_that_is_not_implemented_is_refused(folder, setting, value):
    edit_config(folder, **{setting: value})
    with pytest.raises(ValueError, match=setting):
        Decoder(folder, Dense(), "cpu")


def test_weights_that_the_decoder_does_not_use_are_refused(folder):
    edit_config(folder, num_hidden_layers=LAYERS - 1)
    with pytest.raises(ValueError, match="does not use .*layers.2"):
        Decoder(folder, Dense(), "cpu")


def test_positions_beyond_the_cache_or_the_model_are_refused(folder, tokens):
    decoder = Decoder(folder, Dense(), "cpu")
    cache = Cache(decoder, 3, 20)
    decoder(tokens, cache)
    with pytest.raises(ValueError, match="21 positions do not fit into 20"):
        decoder(tokens[:, :1], cache)
    with pytest.raises(ValueError, match="260 positions do not fit into 256"):
        decoder(tokens.repeat(1, 13))


def test_several_tokens_after_a_filled_cache_are_refused(folder, tokens):
    decoder = Decoder(folder, Dense(), "cpu")
    cache = Cache(decoder, 3, 20)
    decoder(tokens[:, :4], cache)
    with pytest.raises(ValueError, match="one more at a time"):
        decoder(tokens[:, 4:6], cache)
