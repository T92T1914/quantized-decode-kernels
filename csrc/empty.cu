// A kernel that does nothing. The time of its launches is the floor of docs/model.md.

#include "kernels.h"

namespace qdk {
namespace {

__global__ void empty_kernel() {}

}  // namespace

cudaError_t launch_empty(int launches, cudaStream_t stream) {
  for (int i = 0; i < launches; ++i) {
    empty_kernel<<<1, 1, 0, stream>>>();
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
      return error;
    }
  }
  return cudaSuccess;
}

}  // namespace qdk
