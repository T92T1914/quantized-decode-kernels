"""The perplexity and the download, on a small random model, a tiny text and no network."""

import copy
import io
import json
import math
from importlib import metadata

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from conftest import SCRIPTS, VOCABULARY, Dense, load_script
from tokenizers import Tokenizer, models, pre_tokenizers

from quantized_decode_kernels import perplexity, pins
from quantized_decode_kernels.decoder import ATTENTION, MLP, Decoder
from quantized_decode_kernels.quantize import dequantize, quantize_int4, quantize_int8

QUANTIZERS = {"int4": quantize_int4, "int8": quantize_int8}


class Quantized(Dense):
    """A path that multiplies by the weights a format stores, in float32."""

    def __init__(self, fmt):
        self.fmt = fmt

    def store(self, dense):
        return (dequantize(QUANTIZERS[self.fmt](dense)),)


PATHS = {"bf16 matmul": Dense(), "int8 CUDA": Quantized("int8"), "int4 Triton": Quantized("int4")}


def by_hand(model, tokens, length):
    """The sum of the losses that transformers gives for each window on its own."""
    total, count = 0.0, 0
    for piece in tokens.split(length):
        if len(piece) > 1:
            with torch.inference_mode():
                loss = model(input_ids=piece[None], labels=piece[None]).loss.item()
            total += loss * (len(piece) - 1)
            count += len(piece) - 1
    return total, count


# 41 tokens leave a last window of one token, 45 leave one of five.
@pytest.mark.parametrize("size", [40, 41, 45])
def test_the_score_is_the_loss_of_transformers(small_model, folder, size):
    tokens = torch.randint(0, VOCABULARY, (size,), generator=torch.Generator().manual_seed(3))
    total, count = by_hand(small_model, tokens, 8)
    result = perplexity.score(Decoder(folder, Dense(), "cpu"), tokens, 8)
    assert result["predicted_tokens"] == count
    assert result["negative_log_likelihood"] == pytest.approx(total, rel=1e-5)
    assert result["perplexity"] == pytest.approx(math.exp(total / count), rel=1e-4)


def test_the_logarithms_of_a_16_bit_model_are_taken_in_float32(monkeypatch):
    class Sixteen:
        """A decoder whose scores are in the type of the checkpoint."""

        def __call__(self, tokens):
            return tokens

        def scores(self, hidden):
            return torch.zeros(*hidden.shape, 5, dtype=torch.bfloat16)

    seen, loss = [], perplexity.F.cross_entropy

    def cross_entropy(logits, target, **kwargs):
        seen.append(logits.dtype)
        return loss(logits, target, **kwargs)

    monkeypatch.setattr(perplexity.F, "cross_entropy", cross_entropy)
    result = perplexity.score(Sixteen(), torch.tensor([0, 1, 2]), 8)
    assert seen == [torch.float32]
    assert result["perplexity"] == pytest.approx(5)


def test_a_text_with_nothing_to_predict_is_refused(folder):
    with pytest.raises(ValueError, match="no token"):
        perplexity.score(Decoder(folder, Dense(), "cpu"), torch.tensor([1]), 8)


@pytest.fixture
def script(monkeypatch):
    return load_script("measure_perplexity", monkeypatch)


@pytest.fixture
def start(script, monkeypatch, tmp_path, folder):
    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(VOCABULARY)}, unk_token="w0"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words.save(str(folder / "tokenizer.json"))
    text = tmp_path / "text"
    text.mkdir()
    rows = ["w5 w6 w7\n", "", "w8 w9\n"]
    pq.write_table(pa.table({"text": rows}), text / pins.TEXT_FILE)
    for name, files, where in [
        ("MODEL", pins.MODEL, folder),
        ("TOKENIZER", pins.TOKENIZER, folder),
        ("TEXT", pins.TEXT, text),
    ]:
        monkeypatch.setattr(pins, name, {f: pins.sha256_of(where / f) for f in files})
    monkeypatch.setattr(perplexity, "WINDOW", 4)
    monkeypatch.setattr(script, "command", lambda *args: f"answer to {args[1]}")
    out = tmp_path / "results" / "perplexity.json"

    def start(*options, changed=lambda: None, paths=PATHS, device="cpu"):
        monkeypatch.setattr(script, "refuse_a_changed_tree", changed)
        arguments = [str(folder), str(text), str(out), *options]
        monkeypatch.setattr("sys.argv", ["measure_perplexity.py", *arguments])
        script.main(paths, device)
        return json.loads(out.read_text(encoding="utf-8"))

    start.out, start.model, start.text = out, folder, text
    return start


def with_weights_of(model, fmt):
    """The model of transformers with the stored weights of a format in its replaced layers."""
    if fmt == "bf16":
        return model
    model = copy.deepcopy(model)
    for layer in model.model.layers:
        for name in ATTENTION + MLP:
            weight = layer.get_submodule(name).weight
            weight.data = dequantize(QUANTIZERS[fmt](weight.data))
    return model


def test_a_run_reads_the_text_and_scores_every_path(start, small_model):
    record = start()
    assert (record["tokens"], record["window"]) == (5, 4)
    assert record["commit"] == "answer to rev-parse"
    assert record["sha256"] == pins.MODEL | pins.TOKENIZER | pins.TEXT
    assert [(s["path"], s["format"]) for s in record["scores"]] == [
        ("bf16 matmul", "bf16"),
        ("int8 CUDA", "int8"),
        ("int4 Triton", "int4"),
    ]
    for scored in record["scores"]:
        model = with_weights_of(small_model, scored["format"])
        total, count = by_hand(model, torch.tensor([5, 6, 7, 8, 9]), 4)
        assert scored["predicted_tokens"] == count
        assert scored["negative_log_likelihood"] == pytest.approx(total, rel=1e-5)
        assert scored["perplexity"] == pytest.approx(math.exp(total / count), rel=1e-4)
    # The formats lie further apart than that, so a score under the name of another path fails.
    low, middle, high = sorted(s["perplexity"] for s in record["scores"])
    assert middle > 1.001 * low and high > 1.001 * middle


def test_a_run_scores_only_the_paths_it_is_given(start):
    every = {s["path"]: s for s in start()["scores"]}
    start.out.unlink()
    given = ["int4 Triton", "bf16 matmul"]
    scores = start("--path", given[0], "--path", given[1])["scores"]
    assert scores == [every[name] for name in given]


def test_an_unknown_path_is_refused_before_anything_is_scored(start, capsys):
    with pytest.raises(SystemExit):
        start("--path", "bf16 matmul", "--path", "int4 Cuda")
    printed = capsys.readouterr()
    assert "no path is named ['int4 Cuda']" in printed.err
    assert "perplexity" not in printed.out
    assert not start.out.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
@pytest.mark.parametrize("folder", [torch.bfloat16], indirect=True)
def test_a_run_on_the_card_scores_the_six_paths(start, folder):
    from quantized_decode_kernels.paths import PATHS

    record = start(paths=None, device="cuda")
    assert record["triton_windows"] == metadata.version("triton-windows")
    assert [s["path"] for s in record["scores"]] == list(PATHS)
    tokens = torch.tensor([5, 6, 7, 8, 9], device="cuda")
    for scored, path in zip(record["scores"], PATHS.values(), strict=True):
        alone = perplexity.score(Decoder(folder, path), tokens, 4)
        assert scored == {"path": scored["path"], "format": path.fmt, **alone}


@pytest.mark.parametrize(
    "folder_name, file",
    [("model", name) for name in [*pins.MODEL, *pins.TOKENIZER]] + [("text", pins.TEXT_FILE)],
)
def test_a_run_on_another_file_is_refused(start, folder_name, file):
    with open(getattr(start, folder_name) / file, "ab") as other:
        other.write(b" ")
    with pytest.raises(SystemExit, match=f"{file} is not the file"):
        start()
    assert not start.out.exists()


def test_a_run_from_a_changed_tree_is_refused(start):
    def refuse():
        raise SystemExit("the tree must be clean")

    with pytest.raises(SystemExit, match="tree must be clean"):
        start(changed=refuse)
    assert not start.out.exists()


@pytest.fixture
def fetcher(monkeypatch):
    return load_script("fetch_sources", monkeypatch)


def serve(fetcher, monkeypatch, content):
    asked = []

    def urlopen(address, timeout):
        asked.append(address)
        return io.BytesIO(content)

    monkeypatch.setattr(fetcher.urllib.request, "urlopen", urlopen)
    return asked


def sha256(tmp_path, content):
    (tmp_path / "expected").write_bytes(content)
    return pins.sha256_of(tmp_path / "expected")


def test_a_download_is_kept_only_with_the_pinned_hash(fetcher, monkeypatch, tmp_path):
    asked = serve(fetcher, monkeypatch, b"the file")
    target = tmp_path / "folder" / "file"
    with pytest.raises(SystemExit, match="does not have the pinned"):
        fetcher.fetch("address", target, sha256(tmp_path, b"another file"))
    assert list(target.parent.iterdir()) == []
    fetcher.fetch("address", target, sha256(tmp_path, b"the file"))
    fetcher.fetch("address", target, sha256(tmp_path, b"the file"))
    assert target.read_bytes() == b"the file"
    assert asked == ["address"] * 2


def test_a_file_that_differs_is_left_as_it_is(fetcher, monkeypatch, tmp_path):
    asked = serve(fetcher, monkeypatch, b"the file")
    target = tmp_path / "file"
    target.write_bytes(b"mine")
    with pytest.raises(SystemExit, match="left as it is"):
        fetcher.fetch("address", target, sha256(tmp_path, b"the file"))
    assert (target.read_bytes(), asked) == (b"mine", [])


def test_every_address_holds_the_revision_of_the_choices_page(fetcher, tmp_path):
    choices = (SCRIPTS.parent / "docs" / "choices.md").read_text(encoding="utf-8")
    assert pins.MODEL_REVISION in choices and pins.TEXT_REVISION in choices
    files = list(fetcher.downloads(tmp_path / "model", tmp_path / "text"))
    assert [target.name for _, target, _ in files] == [*pins.MODEL, *pins.TOKENIZER, *pins.TEXT]
    for address, target, _ in files:
        revision = pins.TEXT_REVISION if target.name in pins.TEXT else pins.MODEL_REVISION
        assert f"/resolve/{revision}/" in address
