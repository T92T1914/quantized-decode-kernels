// The 4 bit and 8 bit weight kernels of docs/kernels.md.
//
// One warp owns one row of the matrix. Its 32 lanes read neighbouring 16 byte pieces of the row,
// turn the integers into float32 weights and add the products to one float32 sum per vector.
// At the end of the row the lanes add their sums together and lane 0 rounds the total to bfloat16.

#include "kernels.h"

#include <cuda_bf16.h>

namespace qdk {
namespace {

constexpr int kLanes = 32;
constexpr int kRowsPerBlock = 8;
constexpr int kThreadsPerBlock = kLanes * kRowsPerBlock;
// The most vectors that share one read of the weights.
constexpr int kLargestTile = 16;

// A bfloat16 value is the top half of a float32, so both conversions are exact.
__device__ __forceinline__ float low_half(unsigned int pair) {
  return __uint_as_float(pair << 16);
}
__device__ __forceinline__ float high_half(unsigned int pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

// Adds the products of eight neighbouring weights to the sum of each vector.
// x points at the eight activations of the first vector, and stride leads to the next vector.
template <int Tile>
__device__ __forceinline__ void add_products(
    const float (&w)[8], const uint4* x, int64_t stride, float (&sum)[Tile]) {
#pragma unroll
  for (int v = 0; v < Tile; ++v) {
    const uint4 eight = __ldg(x + v * stride);
    const unsigned int pairs[4] = {eight.x, eight.y, eight.z, eight.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sum[v] = fmaf(low_half(pairs[k]), w[2 * k], sum[v]);
      sum[v] = fmaf(high_half(pairs[k]), w[2 * k + 1], sum[v]);
    }
  }
}

// Every lane of the warp must call this, also the lanes that had no weights to read.
template <int Tile>
__device__ __forceinline__ void store_row(
    float (&sum)[Tile], int lane, __nv_bfloat16* y, int64_t rows, int64_t row) {
#pragma unroll
  for (int v = 0; v < Tile; ++v) {
#pragma unroll
    for (int distance = kLanes / 2; distance > 0; distance /= 2) {
      sum[v] += __shfl_xor_sync(0xffffffffu, sum[v], distance);
    }
    if (lane == 0) {
      y[v * rows + row] = __float2bfloat16_rn(sum[v]);
    }
  }
}

template <int Tile>
__global__ void int4_kernel(
    const uint4* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ offset,
    const uint4* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int cols) {
  constexpr int kWeights = 32;  // in one 16 byte load
  const int lane = threadIdx.x % kLanes;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / kLanes;
  if (row >= rows) {
    return;
  }
  const int loads = cols / kWeights;
  const int groups = cols / kGroup;
  float sum[Tile] = {};
  for (int load = lane; load < loads; load += kLanes) {
    const uint4 codes = __ldg(packed + row * loads + load);
    const int64_t group = row * groups + load / (kGroup / kWeights);
    const float s = __bfloat162float(__ldg(scale + group));
    const float b = __bfloat162float(__ldg(offset + group));
    const unsigned int words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float w[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        w[k] = fmaf(s, static_cast<float>((words[i] >> (4 * k)) & 15u), b);
      }
      add_products<Tile>(w, x + 4 * load + i, cols / 8, sum);
    }
  }
  store_row<Tile>(sum, lane, y, rows, row);
}

template <int Tile>
__global__ void int8_kernel(
    const uint4* __restrict__ values,
    const __nv_bfloat16* __restrict__ scale,
    const uint4* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int cols) {
  constexpr int kWeights = 16;  // in one 16 byte load
  const int lane = threadIdx.x % kLanes;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / kLanes;
  if (row >= rows) {
    return;
  }
  const int loads = cols / kWeights;
  const float s = __bfloat162float(__ldg(scale + row));
  float sum[Tile] = {};
  for (int load = lane; load < loads; load += kLanes) {
    const uint4 codes = __ldg(values + row * loads + load);
    const unsigned int words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float w[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        w[k] = s * static_cast<float>(static_cast<signed char>(words[2 * i + k / 4] >> (8 * (k % 4))));
      }
      add_products<Tile>(w, x + 2 * load + i, cols / 8, sum);
    }
  }
  store_row<Tile>(sum, lane, y, rows, row);
}

int blocks_for(int rows) {
  return (rows - 1) / kRowsPerBlock + 1;
}

// Runs the batch in tiles of Tile vectors, then hands what is left to the next smaller tile.
template <int Tile>
void run_int4(const Int4Matrix& w, const Vectors& v, int first, cudaStream_t stream) {
  for (; v.batch - first >= Tile; first += Tile) {
    int4_kernel<Tile><<<blocks_for(w.rows), kThreadsPerBlock, 0, stream>>>(
        reinterpret_cast<const uint4*>(w.packed),
        reinterpret_cast<const __nv_bfloat16*>(w.scale),
        reinterpret_cast<const __nv_bfloat16*>(w.offset),
        reinterpret_cast<const uint4*>(v.x + static_cast<int64_t>(first) * w.cols),
        reinterpret_cast<__nv_bfloat16*>(v.y + static_cast<int64_t>(first) * w.rows),
        w.rows,
        w.cols);
  }
  if constexpr (Tile > 1) {
    run_int4<Tile / 2>(w, v, first, stream);
  }
}

template <int Tile>
void run_int8(const Int8Matrix& w, const Vectors& v, int first, cudaStream_t stream) {
  for (; v.batch - first >= Tile; first += Tile) {
    int8_kernel<Tile><<<blocks_for(w.rows), kThreadsPerBlock, 0, stream>>>(
        reinterpret_cast<const uint4*>(w.values),
        reinterpret_cast<const __nv_bfloat16*>(w.scale),
        reinterpret_cast<const uint4*>(v.x + static_cast<int64_t>(first) * w.cols),
        reinterpret_cast<__nv_bfloat16*>(v.y + static_cast<int64_t>(first) * w.rows),
        w.rows,
        w.cols);
  }
  if constexpr (Tile > 1) {
    run_int8<Tile / 2>(w, v, first, stream);
  }
}

}  // namespace

cudaError_t launch_int4(const Int4Matrix& w, const Vectors& v, cudaStream_t stream) {
  run_int4<kLargestTile>(w, v, 0, stream);
  return cudaGetLastError();
}

cudaError_t launch_int8(const Int8Matrix& w, const Vectors& v, cudaStream_t stream) {
  run_int8<kLargestTile>(w, v, 0, stream);
  return cudaGetLastError();
}

}  // namespace qdk
