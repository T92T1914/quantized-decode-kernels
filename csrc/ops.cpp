// The CUDA kernels as PyTorch operators.
//
// The checks read sizes as SymInt, so the same function serves the real operators and the Meta
// kernels that torch.compile runs on tensors without data.

#include "kernels.h"
#include "ops.h"

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/TypeCast.h>
#include <torch/library.h>

#include <string>

// scripts/build_cuda.py passes the letter h and the hash of the sources in this folder.
#define QDK_TEXT(name) #name
#define QDK_EXPANDED_TEXT(name) QDK_TEXT(name)

namespace {

using at::Tensor;

void check_argument(
    const Tensor& tensor, const char* name, int64_t dim, at::ScalarType type, const Tensor& x) {
  TORCH_CHECK(tensor.dim() == dim, name, " must have ", dim, " dimensions, not ", tensor.dim());
  TORCH_CHECK(
      tensor.scalar_type() == type, name, " must be ", type, ", not ", tensor.scalar_type());
  TORCH_CHECK(
      tensor.device() == x.device(),
      name, " is on ", tensor.device(), " and x is on ", x.device());
}

// Returns the uninitialized (batch, rows) result.
Tensor checked_int4_result(
    const Tensor& x, const Tensor& packed, const Tensor& scale, const Tensor& offset) {
  check_argument(x, "x", 2, at::kBFloat16, x);
  check_argument(packed, "packed", 2, at::kByte, x);
  check_argument(scale, "scale", 2, at::kBFloat16, x);
  check_argument(offset, "offset", 2, at::kBFloat16, x);
  const auto rows = packed.sym_size(0);
  const auto cols = packed.sym_size(1) * 2;
  const auto groups = scale.sym_size(1);
  TORCH_SYM_CHECK(
      (groups * qdk::kGroup).sym_eq(cols),
      "scale has ", groups, " groups of ", qdk::kGroup, " weights and packed has ", cols, " columns");
  TORCH_SYM_CHECK(scale.sym_size(0).sym_eq(rows), "scale and packed differ in rows");
  TORCH_SYM_CHECK(offset.sym_size(0).sym_eq(rows), "offset and packed differ in rows");
  TORCH_SYM_CHECK(offset.sym_size(1).sym_eq(groups), "offset and scale differ in groups");
  TORCH_SYM_CHECK(
      x.sym_size(1).sym_eq(cols), "x has ", x.sym_size(1), " columns and the weight has ", cols);
  return at::empty_symint({x.sym_size(0), rows}, x.options());
}

Tensor checked_int8_result(const Tensor& x, const Tensor& values, const Tensor& scale) {
  check_argument(x, "x", 2, at::kBFloat16, x);
  check_argument(values, "values", 2, at::kChar, x);
  check_argument(scale, "scale", 1, at::kBFloat16, x);
  const auto rows = values.sym_size(0);
  const auto cols = values.sym_size(1);
  TORCH_SYM_CHECK(
      (cols % qdk::kLoadBytes).sym_eq(0),
      "the input size ", cols, " is not a multiple of ", qdk::kLoadBytes);
  TORCH_SYM_CHECK(scale.sym_size(0).sym_eq(rows), "scale and values differ in rows");
  TORCH_SYM_CHECK(
      x.sym_size(1).sym_eq(cols), "x has ", x.sym_size(1), " columns and the weight has ", cols);
  return at::empty_symint({x.sym_size(0), rows}, x.options());
}

// A row major tensor whose first element sits on a 16 byte boundary. A view can start anywhere,
// and a load from an address that is not aligned stops the kernel with an error.
Tensor loadable(const Tensor& tensor) {
  Tensor dense = tensor.contiguous();
  if (reinterpret_cast<uintptr_t>(dense.const_data_ptr()) % qdk::kLoadBytes != 0) {
    dense = dense.clone();
  }
  return dense;
}

template <typename T>
const T* pointer(const Tensor& tensor) {
  return static_cast<const T*>(tensor.const_data_ptr());
}

int as_int(int64_t size) {
  return c10::checked_convert<int>(size, "int");
}

}  // namespace

namespace qdk {

Tensor int4_linear_cuda(
    const Tensor& x, const Tensor& packed, const Tensor& scale, const Tensor& offset) {
  Tensor y = checked_int4_result(x, packed, scale, offset);
  if (y.numel() == 0) {
    return y;
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const Tensor x_dense = loadable(x);
  const Tensor packed_dense = loadable(packed);
  const Tensor scale_dense = scale.contiguous();
  const Tensor offset_dense = offset.contiguous();
  const qdk::Int4Matrix matrix{
      pointer<uint8_t>(packed_dense),
      pointer<uint16_t>(scale_dense),
      pointer<uint16_t>(offset_dense),
      as_int(packed.size(0)),
      as_int(packed.size(1) * 2)};
  const qdk::Vectors vectors{
      pointer<uint16_t>(x_dense), static_cast<uint16_t*>(y.mutable_data_ptr()), as_int(x.size(0))};
  C10_CUDA_CHECK(qdk::launch_int4(matrix, vectors, c10::cuda::getCurrentCUDAStream()));
  return y;
}

Tensor int8_linear_cuda(const Tensor& x, const Tensor& values, const Tensor& scale) {
  Tensor y = checked_int8_result(x, values, scale);
  if (y.numel() == 0) {
    return y;
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const Tensor x_dense = loadable(x);
  const Tensor values_dense = loadable(values);
  const Tensor scale_dense = scale.contiguous();
  const qdk::Int8Matrix matrix{
      pointer<int8_t>(values_dense),
      pointer<uint16_t>(scale_dense),
      as_int(values.size(0)),
      as_int(values.size(1))};
  const qdk::Vectors vectors{
      pointer<uint16_t>(x_dense), static_cast<uint16_t*>(y.mutable_data_ptr()), as_int(x.size(0))};
  C10_CUDA_CHECK(qdk::launch_int8(matrix, vectors, c10::cuda::getCurrentCUDAStream()));
  return y;
}

}  // namespace qdk

TORCH_LIBRARY(quantized_decode_kernels, m) {
  m.def(
      "int4_linear_cuda(Tensor x, Tensor packed, Tensor scale, Tensor offset) -> Tensor",
      {at::Tag::pt2_compliant_tag});
  m.def(
      "int8_linear_cuda(Tensor x, Tensor values, Tensor scale) -> Tensor",
      {at::Tag::pt2_compliant_tag});
  m.def("cuda_sources_hash() -> str", [] {
    return std::string(QDK_EXPANDED_TEXT(QDK_SOURCES_HASH)).substr(1);
  });
}

TORCH_LIBRARY_IMPL(quantized_decode_kernels, CUDA, m) {
  m.impl("int4_linear_cuda", qdk::int4_linear_cuda);
  m.impl("int8_linear_cuda", qdk::int8_linear_cuda);
}

TORCH_LIBRARY_IMPL(quantized_decode_kernels, Meta, m) {
  m.impl("int4_linear_cuda", checked_int4_result);
  m.impl("int8_linear_cuda", checked_int8_result);
}
