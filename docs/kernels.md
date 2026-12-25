# Kernels

Four kernels multiply a batch of `bfloat16` vectors by a quantized matrix. Each of the two weight formats in [choices.md](choices.md) has one kernel in CUDA and one in Triton. [`csrc/kernels.cu`](../csrc/kernels.cu) holds the CUDA kernels, and [`csrc/ops.cpp`](../csrc/ops.cpp) registers them as PyTorch operators. [`triton_kernels.py`](../src/quantized_decode_kernels/triton_kernels.py) holds the Triton kernels and registers them with `torch.library.triton_op`. [results.md](results.md) holds the time of a call of each.

| Operator in `torch.ops.quantized_decode_kernels` | Arguments after `x` | Input size |
|---|---|---|
| `int4_linear_cuda` | `packed`, `scale`, `offset` | A multiple of 128 |
| `int8_linear_cuda` | `values`, `scale` | A multiple of 16 |
| `int4_linear_triton` | `packed`, `scale`, `offset` | A multiple of 128 |
| `int8_linear_triton` | `values`, `scale` | Any |

`x` is a `bfloat16` matrix with one vector in each row, and so is the result. The weight arguments are the tensors that the reference quantizers return. The modules `cuda_kernels` and `triton_kernels` each have a function `linear(x, weight)` that picks the operator from the type of the weight.

## One row in CUDA

A warp is a group of 32 threads that the card runs together. In both CUDA kernels one warp computes one row of the matrix, and a block of eight warps computes eight rows.

Each of the 32 lanes of a warp loads 16 neighbouring bytes of the row, which hold 32 weights in 4 bits or 16 weights in 8 bits. Together the lanes read 512 bytes without a gap. A row of 2048 weights in 4 bits takes two such loads for each lane, and a row of 8192 weights in 8 bits takes 16.

A lane turns its integers into float32 weights, multiplies them by the matching activations and keeps one float32 sum for each vector. At the end of the row the lanes add their sums in five exchanges, and one lane rounds the total to `bfloat16`.

For example, take the byte `0x53` in a group with scale 0.5 and offset -1. The low nibble 3 is the even column and stands for 0.5 * 3 - 1 = 0.5. The high nibble 5 stands for 0.5 * 5 - 1 = 1.5. With activations 2 and 4 the byte adds 2 * 0.5 + 4 * 1.5 = 7 to the sum.

## The weight is rebuilt before it is multiplied

A 4 bit group can also be summed without rebuilding its weights:

```
sum_j x_j (s u_j + b) = s * sum_j x_j u_j + b * sum_j x_j
```

In a group with weights on both sides of zero, `b` is negative and `s u_j` is not, so the two parts on the right can each be much larger than the sum of the products `x_j w_j`. Their rounding error follows the size of the parts, while the bound in [tolerance.md](tolerance.md) is written in terms of the weights. The kernels therefore form `s u + b` first. They then follow the steps the bound assumes, which are float32 weights, float32 sums and one rounding at the end.

## One block in Triton

A Triton program describes the work of one block, and the compiler decides which thread does what. In both Triton kernels a block computes eight rows for one tile of vectors. It walks along the rows 128 weights at a time, which is one group of the 4 bit format, rebuilds those weights in float32 and adds their products to the sums with `tl.dot`.

`tl.dot` cuts float32 inputs to the 19 bits of TF32 unless it is told otherwise ([Triton documentation](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)). The bound in [tolerance.md](tolerance.md) assumes float32 throughout, so the kernels pass `input_precision="ieee"`.

A block has 128 threads, and each of them adds up one sum. A tile of 16 vectors has 8 by 16 sums, one for each thread. A smaller tile has fewer sums, and several threads then compute the same one. For a single vector every sum is computed 16 times. This does not change a result, but it is arithmetic that the bandwidth model does not count.

## Batches

A CUDA call cuts its batch into tiles of 16, 8, 4, 2 and 1 vectors, the largest first. The vectors of a tile share one read of the matrix. The batch sizes in [model.md](model.md) are 1, 2, 4, 8 and 16, so each of them is a single tile and reads the weights once, as the model assumes. A batch of 5 is a tile of 4 and a tile of 1 and reads the weights twice.

A Triton call uses one tile size, the smallest power of two that holds the batch, up to 16. A batch of 5 is a tile of 8 with three places left out, and it reads the weights once. A batch of 17 is two tiles of 16.

## Arguments the operators copy or refuse

The rows of every argument have to be stored one directly after the other, and an argument that is stored in another way is copied before the kernel starts. The 16 byte loads of the CUDA kernels also need an address that is a multiple of 16, so the CUDA operators copy activations and weight integers that do not start on such an address. The copy moves bytes that the bandwidth model does not count. A wrong type, shape or device raises an error. The Triton kernels compute positions in 32 bits, so their operators also refuse a tensor of 2^31 elements or more. They refuse more than 1,048,560 vectors, because CUDA limits the number of blocks in one direction, and tensors on a card that is not the current one. The operators have no derivative and serve inference only.

## Build

The CUDA kernels have to be built. The build needs a C++ compiler and nvcc 13.0. On Windows the C++ compiler comes from Visual Studio 2022 Build Tools. The `cuda` extra installs nvcc from NVIDIA's packages on PyPI, which carry NVIDIA's own license.

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[cuda,triton,test]"
python scripts/build_cuda.py
python -m pytest -q
```

The library carries a hash of the files in `csrc`, and importing `cuda_kernels` fails when they have changed since the build. The library is built for the RTX 4090. `TORCH_CUDA_ARCH_LIST` selects another card. The build has run on Windows only. Triton compiles its kernels on their first call.

## What the tests cover

The tests in [`tests/test_kernels.py`](../tests/test_kernels.py) run on the card with random weights in which every group has its own size and center.

1. Each kernel stays inside the tolerance for the three layer shapes at batch sizes 1, 2, 4, 8 and 16, and for small matrices that leave part of a block or a warp idle, at batch sizes 1, 3, 5, 31 and 33.
2. A unit vector as input returns one column of the matrix. Over all unit vectors, each kernel returns every stored weight of the three layer shapes exactly, after rounding to `bfloat16`.
3. Weights read with one mistake, such as swapped nibbles or the scale of the next group, fall outside the tolerance in more than half of the outputs.
4. `torch.library.opcheck` passes on all four operators.
5. The Triton kernels leave the memory around the result unchanged.

The tests do not cover speed or the weights of the chosen model.

## Limits

The CUDA kernels never divide a row between warps. A matrix of 2048 rows therefore occupies 2048 warps, which is 16 for each of the 128 multiprocessors of an RTX 4090. The calls of `int8 CUDA` on 2048 by 2048 take 0.97 to 1.05 times the predicted time up to batch 8 ([results.md](results.md)). About two thirds of that prediction is the launch floor, so this does not show that 2048 rows use the full memory bandwidth of the card.
