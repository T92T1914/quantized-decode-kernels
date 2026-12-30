// The products of ops.cpp, for step.cpp to call without a lookup of the operator.
#pragma once

#include <ATen/core/Tensor.h>

namespace qdk {

at::Tensor int4_linear_cuda(
    const at::Tensor& x,
    const at::Tensor& packed,
    const at::Tensor& scale,
    const at::Tensor& offset);
at::Tensor int8_linear_cuda(
    const at::Tensor& x, const at::Tensor& values, const at::Tensor& scale);

}  // namespace qdk
