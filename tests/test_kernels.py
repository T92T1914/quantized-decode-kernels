"""The kernels against the float32 reference. Skipped where torch sees no CUDA card."""

from functools import lru_cache

import pytest
import torch

from quantized_decode_kernels.cost import BATCHES, SHAPES
from quantized_decode_kernels.quantize import (
    GROUP,
    Int4Weight,
    Int8Weight,
    dequantize,
    quantize_int4,
    quantize_int8,
)
from quantized_decode_kernels.reference import reference_linear, tolerance

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA card", allow_module_level=True)

from quantized_decode_kernels import cuda_kernels, triton_kernels  # noqa: E402

QUANTIZERS = {"int4": quantize_int4, "int8": quantize_int8}
both_formats = pytest.mark.parametrize("fmt", QUANTIZERS)


@pytest.fixture(params=[cuda_kernels, triton_kernels], ids=["cuda", "triton"])
def kernels(request):
    return request.param


@lru_cache(maxsize=None)
def weight(fmt, rows, cols):
    """Every group and every row has its own size and center, so a wrong scale cannot hide."""
    g = torch.Generator().manual_seed(rows + cols)
    dense = torch.randn(rows, cols, generator=g) * 0.02
    columns = torch.arange(cols) // GROUP
    size = 1 + 3 * torch.rand(rows, int(columns[-1]) + 1, generator=g)
    center = 0.05 * torch.randn(rows, int(columns[-1]) + 1, generator=g)
    return QUANTIZERS[fmt](dense * size[:, columns] + center[:, columns])


def activations(batch, cols):
    g = torch.Generator().manual_seed(batch * cols + 1)
    return torch.randn(batch, cols, generator=g).to(torch.bfloat16)


def on_card(q):
    return type(q)(*(t.cuda() for t in q))


def run(kernels, x, q):
    y = kernels.linear(x.cuda(), on_card(q))
    assert y.dtype == torch.bfloat16 and y.is_cuda
    return y.cpu()


def inside(y, x, q):
    difference = (y.double() - reference_linear(x, q).double()).abs()
    return difference <= tolerance(x, q)


@both_formats
@pytest.mark.parametrize("rows, cols", SHAPES)
@pytest.mark.parametrize("batch", BATCHES)
def test_every_layer_shape_and_batch_is_inside_the_tolerance(kernels, fmt, rows, cols, batch):
    x, q = activations(batch, cols), weight(fmt, rows, cols)
    assert inside(run(kernels, x, q), x, q).all()


@both_formats
@pytest.mark.parametrize("rows, cols", SHAPES)
def test_unit_vectors_return_every_stored_weight_exactly(kernels, fmt, rows, cols):
    # Row j of the result is column j of the matrix, so one wrong nibble, scale or position fails.
    q = weight(fmt, rows, cols)
    y = run(kernels, torch.eye(cols, dtype=torch.bfloat16), q)
    assert torch.equal(y.T, dequantize(q).to(torch.bfloat16))


# Row counts around the 8 rows of a block, and column counts that leave lanes of a warp idle.
EDGES = [("int4", 1, 128), ("int4", 7, 384), ("int4", 9, 1152), ("int4", 17, 2048 + 128)]
EDGES += [("int8", 1, 16), ("int8", 7, 48), ("int8", 9, 528), ("int8", 17, 2048 + 16)]


@pytest.mark.parametrize("fmt, rows, cols", EDGES)
@pytest.mark.parametrize("batch", [1, 3, 5, 31, 33])
def test_partial_blocks_warps_and_tiles(kernels, fmt, rows, cols, batch):
    x, q = activations(batch, cols), weight(fmt, rows, cols)
    assert inside(run(kernels, x, q), x, q).all()


def damaged(fmt):
    """Weights as a kernel with one mistake would read them."""
    q = weight(fmt, 64, 2048)
    if fmt == "int8":
        return q, {
            "next row's scale": Int8Weight(q.values, q.scale.roll(-1)),
            "bytes reversed in a word": Int8Weight(
                q.values.reshape(64, -1, 4).flip(-1).reshape(64, -1), q.scale
            ),
            "last load dropped": Int8Weight(
                torch.cat((q.values[:, :-16], torch.zeros(64, 16, dtype=torch.int8)), 1), q.scale
            ),
        }
    return q, {
        "nibbles swapped": Int4Weight((q.packed << 4) | (q.packed >> 4), q.scale, q.offset),
        "next group's scale": Int4Weight(q.packed, q.scale.roll(-1, 1), q.offset),
        "next group's offset": Int4Weight(q.packed, q.scale, q.offset.roll(-1, 1)),
        "no offset": Int4Weight(q.packed, q.scale, torch.zeros_like(q.offset)),
    }


@both_formats
def test_the_tolerance_catches_likely_kernel_mistakes(kernels, fmt):
    q, mistakes = damaged(fmt)
    x = activations(4, 2048)
    assert inside(run(kernels, x, q), x, q).all()
    for name, wrong in mistakes.items():
        caught = ~inside(run(kernels, x, wrong), x, q)
        assert caught.float().mean() > 0.5, name


def one_element_in(tensor):
    longer = torch.cat((tensor.new_zeros(1), tensor.flatten()))
    view = longer[1:].view(tensor.shape)
    assert view.is_contiguous() and view.data_ptr() % 16 == tensor.element_size()
    return view


@both_formats
def test_views_give_the_same_result_as_copies(kernels, fmt):
    q = weight(fmt, 64, 2048)
    x = activations(3, 2048)
    expected = run(kernels, x, q)
    # A view that starts one element into its storage is contiguous but not on a 16 byte boundary.
    moved = [one_element_in(t.cuda()) for t in (x, *q)]
    assert torch.equal(kernels.linear(moved[0], type(q)(*moved[1:])).cpu(), expected)
    # Transposed storage for the activations and for every part of the weight.
    turned = type(q)(*(t.cuda().t().contiguous().t() for t in q))
    assert not turned[0].is_contiguous()
    assert torch.equal(kernels.linear(x.cuda().t().contiguous().t(), turned).cpu(), expected)


@both_formats
def test_empty_batch_and_empty_matrix(kernels, fmt):
    q = weight(fmt, 64, 2048)
    assert run(kernels, torch.zeros(0, 2048, dtype=torch.bfloat16), q).shape == (0, 64)
    none = type(q)(*(t[:0] for t in q))
    assert run(kernels, activations(2, 2048), none).shape == (2, 0)


def test_wrong_arguments_raise(kernels):
    x = activations(2, 256).cuda()
    four, eight = on_card(weight("int4", 8, 256)), on_card(weight("int8", 8, 256))
    bad = [
        (x.float(), four),
        (x[0], four),
        (x[:, :128], four),
        (x.cpu(), four),
        (x, four._replace(packed=four.packed.char())),
        (x, four._replace(scale=four.scale[:, :1])),
        (x, four._replace(scale=four.scale[:4])),
        (x, four._replace(offset=four.offset[:, :1])),
        (x, four._replace(offset=four.offset[:4])),
        (x, four._replace(offset=four.offset.cpu())),
        (x.float(), eight),
        (x[:, :128], eight),
        (x, eight._replace(values=eight.values.byte())),
        (x, eight._replace(scale=eight.scale[:4])),
        (x, eight._replace(scale=eight.scale.cpu())),
        (x.cpu(), weight("int4", 8, 256)),
        (x.cpu(), weight("int8", 8, 256)),
    ]
    for arguments in bad:
        with pytest.raises(RuntimeError):
            kernels.linear(*arguments)


@both_formats
def test_triton_writes_nothing_outside_the_result(fmt):
    # 9 rows and 3 vectors fill neither the last block of 8 rows nor the tile of 4 vectors.
    q, x = on_card(weight(fmt, 9, 256)), activations(3, 256).cuda()
    around = torch.full((64 + 3 * 9 + 64,), 7.0, dtype=torch.bfloat16, device="cuda")
    y = around[64:-64].view(3, 9)
    run_kernel = {"int4": triton_kernels._run_int4, "int8": triton_kernels._run_int8}[fmt]
    run_kernel(x, *q, y)
    assert torch.equal(y, triton_kernels.linear(x, q))
    assert (around[:64] == 7).all() and (around[-64:] == 7).all()


def expanded(shape, dtype):
    """One stored element behind every position, so a large size takes no memory."""
    return torch.zeros([1] * len(shape), dtype=dtype, device="cuda").expand(shape)


def test_triton_refuses_what_its_kernels_cannot_address(monkeypatch):
    x, q = activations(2, 256).cuda(), on_card(weight("int8", 8, 256))
    rows = 2**31 // 256
    large = Int8Weight(expanded((rows, 256), torch.int8), expanded((rows,), torch.bfloat16))
    with pytest.raises(RuntimeError, match="values has 2"):
        triton_kernels.linear(x, large)
    with pytest.raises(RuntimeError, match="more than 1048560 vectors"):
        triton_kernels.linear(expanded((1048561, 256), torch.bfloat16), q)
    # The machine has one card, so a second one is only pretended.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    with pytest.raises(RuntimeError, match="not on card 1"):
        triton_kernels.linear(x, q)


def test_an_int8_input_size_that_is_not_a_multiple_of_16():
    x, q = activations(2, 24), weight("int8", 8, 24)
    with pytest.raises(RuntimeError):
        run(cuda_kernels, x, q)
    assert inside(run(triton_kernels, x, q), x, q).all()


@both_formats
@pytest.mark.parametrize("batch", [1, 3])
def test_opcheck(kernels, fmt, batch):
    operator = {"int4": kernels.int4_linear, "int8": kernels.int8_linear}[fmt]
    arguments = (activations(batch, 256).cuda(), *on_card(weight(fmt, 8, 256)))
    results = torch.library.opcheck(operator, arguments)
    assert set(results.values()) == {"SUCCESS"}
