# CUDA kernels

Two kernels multiply a batch of `bfloat16` vectors by a quantized matrix, one kernel for each weight format in [choices.md](choices.md). [`csrc/kernels.cu`](../csrc/kernels.cu) holds the kernels, and [`csrc/ops.cpp`](../csrc/ops.cpp) registers them as PyTorch operators. Neither kernel has been timed.

| Operator in `torch.ops.quantized_decode_kernels` | Arguments after `x` | Input size |
|---|---|---|
| `int4_linear_cuda` | `packed`, `scale`, `offset` | A multiple of 128 |
| `int8_linear_cuda` | `values`, `scale` | A multiple of 16 |

`x` is a `bfloat16` matrix with one vector in each row, and so is the result. The weight arguments are the tensors that the reference quantizers return. `quantized_decode_kernels.cuda_kernels.linear(x, weight)` picks the operator from the type of the weight.

## One row

A warp is a group of 32 threads that the card runs together. In both kernels one warp computes one row of the matrix, and a block of eight warps computes eight rows.

Each of the 32 lanes of a warp loads 16 neighbouring bytes of the row, which hold 32 weights in 4 bits or 16 weights in 8 bits. Together the lanes read 512 bytes without a gap. A row of 2048 weights in 4 bits takes two such loads for each lane, and a row of 8192 weights in 8 bits takes 16.

A lane turns its integers into float32 weights, multiplies them by the matching activations and keeps one float32 sum for each vector. At the end of the row the lanes add their sums in five exchanges, and one lane rounds the total to `bfloat16`.

For example, take the byte `0x53` in a group with scale 0.5 and offset -1. The low nibble 3 is the even column and stands for 0.5 * 3 - 1 = 0.5. The high nibble 5 stands for 0.5 * 5 - 1 = 1.5. With activations 2 and 4 the byte adds 2 * 0.5 + 4 * 1.5 = 7 to the sum.

## The weight is rebuilt before it is multiplied

A 4 bit group can also be summed without rebuilding its weights:

```
sum_j x_j (s u_j + b) = s * sum_j x_j u_j + b * sum_j x_j
```

In a group with weights on both sides of zero, `b` is negative and `s u_j` is not, so the two parts on the right can each be much larger than the sum of the products `x_j w_j`. Their rounding error follows the size of the parts, while the bound in [tolerance.md](tolerance.md) is written in terms of the weights. The kernel therefore forms `s u + b` first, with one fused multiply and add for each weight. It then follows the steps the bound assumes, which are float32 weights, float32 sums and one rounding at the end.

## Batches

A call cuts its batch into tiles of 16, 8, 4, 2 and 1 vectors, the largest first. The vectors of a tile share one read of the matrix. The batch sizes in [model.md](model.md) are 1, 2, 4, 8 and 16, so each of them is a single tile and reads the weights once, as the model assumes. A batch of 5 is a tile of 4 and a tile of 1 and reads the weights twice.

## Arguments the operators copy or refuse

A 16 byte load needs an address that is a multiple of 16. Activations or weight integers that do not start on such an address are copied before the kernel starts, and so is any argument whose rows are not stored one directly after the other. The copy moves bytes that the bandwidth model does not count. A wrong type, shape or device raises an error. The operators have no derivative and serve inference only.

## Build

The build needs a C++ compiler and nvcc 13.0. On Windows the C++ compiler comes from Visual Studio 2022 Build Tools. The `cuda` extra installs nvcc from NVIDIA's packages on PyPI, which carry NVIDIA's own license.

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[cuda,test]"
python scripts/build_cuda.py
python -m pytest -q
```

The library is built for the RTX 4090. `TORCH_CUDA_ARCH_LIST` selects another card. The build has run on Windows only.

## What the tests cover

The tests in [`tests/test_kernels.py`](../tests/test_kernels.py) run on the card with random weights in which every group has its own size and center.

1. Each kernel stays inside the tolerance for the three layer shapes at batch sizes 1, 2, 4, 8 and 16, and for small matrices that leave part of a block or a warp idle, at batch sizes 1, 3, 5, 31 and 33.
2. A unit vector as input returns one column of the matrix. Over all unit vectors, each kernel returns every stored weight of the three layer shapes exactly, after rounding to `bfloat16`.
3. Weights read with one mistake, such as swapped nibbles or the scale of the next group, fall outside the tolerance in more than half of the outputs.
4. `torch.library.opcheck` passes on both operators.

The tests do not cover speed or the weights of the chosen model.

## Limits

A row is never divided between warps. A matrix of 2048 rows therefore occupies 2048 warps, which is 16 for each of the 128 multiprocessors of an RTX 4090. Whether that is enough to use the full memory bandwidth of the card has not been measured.
