"""The decode step launched from C++ against the one of decoder.py. Skipped without a card."""

import copy

import pytest
import torch
from conftest import load_script
from torch.library import opcheck
from torch.profiler import ProfilerActivity, profile, record_function

from quantized_decode_kernels.cost import BATCHES
from quantized_decode_kernels.decoder import Cache, Decoder
from quantized_decode_kernels.launches import LAUNCHES

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA card", allow_module_level=True)

from quantized_decode_kernels.cpp_step import NAMES, CppStep, empty_launches  # noqa: E402
from quantized_decode_kernels.paths import PATHS  # noqa: E402


@pytest.fixture(scope="module")
def checkpoint(small_model, tmp_path_factory):
    folder = tmp_path_factory.mktemp("bf16")
    copy.deepcopy(small_model).to(torch.bfloat16).save_pretrained(folder)
    return folder


def kernels(operation):
    """The number of launches of a call, its kernels in the order of the card, and its waits."""
    operation()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        with record_function("the call"):
            operation()
        torch.cuda.synchronize()
    events = profiler.events()
    ran = sorted(
        (e for e in events if e.activity_type == "kernel"), key=lambda e: e.time_range.start
    )
    # The card has a span of this name too, over the kernels of the call.
    (span,) = [
        e.time_range
        for e in events
        if e.name == "the call" and e.activity_type == "user_annotation"
    ]
    during = [e.name for e in events if span.start <= e.time_range.start <= span.end]
    # Every wait for the card has this word in its name, and reading a number back needs one.
    waits = [name for name in during if "Synchronize" in name]
    return sum("LaunchKernel" in name for name in during), [e.name for e in ran], waits


@pytest.mark.parametrize("batch", (1, 3, 16))
@pytest.mark.parametrize("name", NAMES)
def test_both_ways_give_the_same_tokens_and_the_same_cache(name, batch, checkpoint):
    decoder = Decoder(checkpoint, PATHS[name])
    step = CppStep(decoder, name)
    vocabulary = len(decoder.embedding)
    g = torch.Generator().manual_seed(batch)
    prompt = torch.randint(vocabulary, (batch, 7), generator=g).cuda()
    # A random model says the same word again and again, so it is not fed its own tokens.
    fed = torch.randint(vocabulary, (20, batch, 1), generator=g).cuda()
    ways = {}
    for way in (decoder, step):
        cache = Cache(decoder, batch, 27)
        decoder.next_token(prompt, cache)
        tokens = [way.next_token(token, cache) for token in fed]
        assert cache.used == 27
        ways[way] = torch.cat(tokens, dim=1), cache.keys, cache.values
    for a, b in zip(*ways.values(), strict=True):
        assert torch.equal(a, b)
    assert len(ways[step][0].unique()) > 1 and ways[step][1].count_nonzero()


@torch.inference_mode()
def test_both_ways_launch_the_same_kernels(monkeypatch, tmp_path):
    load_script("time_launches", monkeypatch).write_small_model(tmp_path)
    for name in NAMES:
        decoder = Decoder(tmp_path, PATHS[name])
        step = CppStep(decoder, name)
        for batch in BATCHES:
            seen = []
            for way in (decoder, step):
                cache = Cache(decoder, batch, 6)
                token = decoder.next_token(torch.ones(batch, 4, dtype=torch.long).cuda(), cache)
                seen.append(kernels(lambda w=way, t=token, c=cache: w.next_token(t, c)))
            assert seen[0] == seen[1], (name, batch)
            launches, names, waits = seen[1]
            assert launches == len(names) == LAUNCHES and not waits


def test_the_empty_kernel_is_launched_as_often_as_asked():
    launches, names, waits = kernels(lambda: empty_launches(LAUNCHES))
    assert launches == len(names) == LAUNCHES and not waits
    assert len(set(names)) == 1 and "empty_kernel" in names[0]


def arguments(decoder, name, batch=2):
    step = CppStep(decoder, name)
    cache = Cache(decoder, batch, 6)
    token = decoder.next_token(torch.ones(batch, 4, dtype=torch.long).cuda(), cache)
    return [name, token, step.weights, cache.keys, cache.values, cache.used, step.eps]


@pytest.mark.parametrize("name", NAMES)
def test_the_step_is_registered_as_its_schema_says(name, checkpoint):
    given = arguments(Decoder(checkpoint, PATHS[name]), name)
    opcheck(torch.ops.quantized_decode_kernels.next_token.default, tuple(given))


def test_arguments_that_do_not_belong_together_are_refused(checkpoint):
    operator = torch.ops.quantized_decode_kernels.next_token.default
    given = arguments(Decoder(checkpoint, PATHS["bf16 matmul"]), "bf16 matmul")
    for place, wrong, message in (
        (0, "int4 Triton", "no step in C\\+\\+ for the path int4 Triton"),
        (0, "int8 CUDA", "int8 CUDA takes .* tensors for 3 layers"),
        (1, given[1][:1], "one token for each of the 2 rows"),
        (1, given[1].repeat(1, 2), "a step takes one token for each row"),
        (2, given[2][:-1], "bf16 matmul takes .* tensors for 3 layers"),
        (3, given[3][:, :, :, :5], "keys and values differ in dimension 3"),
        (5, 6, "7 positions do not fit into 6"),
        (5, -1, "the cache cannot hold -1 tokens"),
    ):
        with pytest.raises(RuntimeError, match=message):
            operator(*given[:place], wrong, *given[place + 1 :])
