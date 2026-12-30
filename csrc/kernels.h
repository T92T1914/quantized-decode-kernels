// The launch interface of the CUDA kernels. It names no torch type, so nvcc never parses torch.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace qdk {

// Weights that share one scale and offset in the 4 bit format.
constexpr int kGroup = 128;
// A lane reads 16 bytes at a time. Matrices and activations must start on this boundary.
constexpr int kLoadBytes = 16;

// Row major (batch, cols) activations and (batch, rows) results, both bfloat16 bits.
struct Vectors {
  const uint16_t* x;
  uint16_t* y;
  int batch;
};

struct Int4Matrix {
  const uint8_t* packed;  // rows by cols / 2, even column in the low nibble
  const uint16_t* scale;  // rows by cols / kGroup, bfloat16 bits
  const uint16_t* offset;
  int rows;
  int cols;  // a multiple of kGroup
};

struct Int8Matrix {
  const int8_t* values;   // rows by cols
  const uint16_t* scale;  // rows, bfloat16 bits
  int rows;
  int cols;  // a multiple of kLoadBytes
};

// rows and batch must be positive.
cudaError_t launch_int4(const Int4Matrix& w, const Vectors& v, cudaStream_t stream);
cudaError_t launch_int8(const Int8Matrix& w, const Vectors& v, cudaStream_t stream);
// Launches a kernel that does nothing, one launch after the other.
cudaError_t launch_empty(int launches, cudaStream_t stream);

}  // namespace qdk
