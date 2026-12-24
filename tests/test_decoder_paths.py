"""The decoder with every compared path on the card. Skipped where torch sees no CUDA card."""

import copy
import itertools
from pathlib import Path

import pytest
import torch
from torch.profiler import ProfilerActivity, profile
from transformers import DynamicCache, LlamaForCausalLM, StaticCache

from quantized_decode_kernels.cost import BATCHES, FORMATS
from quantized_decode_kernels.decoder import Cache, Decoder
from quantized_decode_kernels.quantize import dequantize, quantize_int4, quantize_int8

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA card", allow_module_level=True)

from quantized_decode_kernels import paths  # noqa: E402

PATHS = paths.PATHS


def reference_path(fmt):
    """The reference quantizer of a format with the float32 product of docs/tolerance.md."""

    def store(dense):
        if fmt == "bf16":
            return (dense,)
        return (dequantize({"int4": quantize_int4, "int8": quantize_int8}[fmt](dense)),)

    return paths.Path(fmt, store, lambda x, dense: (x.float() @ dense.T).to(torch.bfloat16))


@pytest.fixture
def checkpoint(small_model, tmp_path):
    copy.deepcopy(small_model).to(torch.bfloat16).save_pretrained(tmp_path / "bf16")
    return tmp_path / "bf16"


def distance(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("name", PATHS)
def test_the_decoder_gives_the_scores_of_the_reference(name, checkpoint, tokens):
    tokens, path = tokens.cuda(), PATHS[name]
    decoder = Decoder(checkpoint, path)
    cache = Cache(decoder, 3, 20)
    steps = [decoder(tokens[:, :15], cache)]
    steps += [decoder(tokens[:, i : i + 1], cache) for i in range(15, 20)]
    scores = decoder.scores(torch.cat(steps, dim=1)).float()

    def reference(fmt):
        decoder = Decoder(checkpoint, reference_path(fmt))
        return decoder.scores(decoder(tokens)).float()

    # Rounding moves the scores by less than 1 percent. The 8 bit weights alone move them by more,
    # so a path that reads other weights than its own is noticed.
    assert distance(scores, reference(path.fmt)) < 0.01
    if path.fmt != "bf16":
        assert distance(reference("bf16"), reference(path.fmt)) > 0.015


def launches(operation):
    """How many kernels a call launches, counted in its second run."""
    operation()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        operation()
        torch.cuda.synchronize()
    return sum("LaunchKernel" in event.name for event in profiler.events())


@torch.inference_mode()
def test_the_document_holds_the_launches_of_a_step(small_model, tmp_path):
    config = copy.deepcopy(small_model.config)
    config.num_hidden_layers = 24
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    counts = set()
    for path in PATHS.values():
        decoder = Decoder(tmp_path, path)
        for batch in BATCHES:
            cache = Cache(decoder, batch, 6)
            prompt = torch.ones(batch, 4, dtype=torch.long, device="cuda")
            token = decoder.next_token(prompt, cache)
            counts.add(launches(lambda d=decoder, t=token, c=cache: d.next_token(t, c)))
    model = LlamaForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16).cuda()
    theirs = []
    for cache in (DynamicCache(), StaticCache(config=config, max_cache_len=64)):
        model(input_ids=prompt, cache=cache)
        theirs.append(launches(lambda c=cache: model(input_ids=token, cache=c).logits.argmax(-1)))
    assert (counts, theirs) == ({580}, [1030, 1181])
    text = (Path(__file__).parents[1] / "docs" / "decoder.md").read_text(encoding="utf-8")
    assert all(f"{count:,}" in text for count in (580, 1030, 1181))


def test_the_decode_script_runs_every_path_on_the_card(time_decode, checkpoint, monkeypatch):
    # Two steps for each case and no clock.
    def run_twice(step):
        step(), step()
        return [1.0], [2.0]

    finite, scores = [], Decoder.scores

    def watched(decoder, hidden):
        result = scores(decoder, hidden)
        finite.append(result.isfinite().all().item())
        return result

    monkeypatch.setattr(time_decode, "time_steps", run_twice)
    monkeypatch.setattr(Decoder, "scores", watched)
    prediction = {"seconds": 1.0, "saved_seconds": 1.0}
    predicted = {case: prediction for case in itertools.product(FORMATS, BATCHES)}
    record = {}
    time_decode.time_everything(PATHS, checkpoint, predicted, record)
    assert [(t["path"], t["batch"]) for t in record["timings"]] == [
        (name, batch) for name in PATHS for batch in BATCHES
    ]
    # A prompt and two steps, for every batch size once untimed and once timed.
    assert finite == [True] * 3 * 2 * len(BATCHES) * len(PATHS)
