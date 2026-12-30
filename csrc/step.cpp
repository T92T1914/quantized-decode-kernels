// One decode step of decoder.py, launched from C++ in one call.
//
// It calls the same torch functions and the same kernels as the Python code, in the same order.
// Each function here has the name of the method that it repeats. All launches happen inside one
// call, so a step runs no Python code between them, and torch releases the interpreter lock for it.
//
// The checks read sizes as SymInt, as in ops.cpp.

#include "kernels.h"
#include "ops.h"

#include <ATen/TensorOperators.h>
#include <ATen/ops/_weight_int4pack_mm.h>
#include <ATen/ops/addcmul.h>
#include <ATen/ops/argmax.h>
#include <ATen/ops/embedding.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/roll.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/silu.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <string_view>

namespace {

using at::Tensor;
using Tensors = at::ArrayRef<Tensor>;

// The way one path multiplies a batch of vectors by the tensors that it stores for a matrix.
struct Path {
  const char* name;
  size_t tensors;
  Tensor (*call)(const Tensor& x, Tensors weight);
};

const Path kPaths[] = {
    {"int4 CUDA", 3,
     [](const Tensor& x, Tensors w) { return qdk::int4_linear_cuda(x, w[0], w[1], w[2]); }},
    {"int8 CUDA", 2,
     [](const Tensor& x, Tensors w) { return qdk::int8_linear_cuda(x, w[0], w[1]); }},
    {"int4 torch", 2,
     [](const Tensor& x, Tensors w) {
       return at::_weight_int4pack_mm(x, w[0], qdk::kGroup, w[1]);
     }},
    {"bf16 matmul", 1, [](const Tensor& x, Tensors w) { return at::matmul(x, w[0].t()); }},
};

const Path& find_path(std::string_view name) {
  for (const Path& path : kPaths) {
    if (name == path.name) {
      return path;
    }
  }
  TORCH_CHECK(false, "there is no step in C++ for the path ", name);
}

// The matrices of a layer in the order of ATTENTION and MLP in decoder.py.
enum Matrix { kQuery, kKey, kValue, kOutput, kGate, kUp, kDown, kMatrices };
constexpr size_t kNorms = 2;
// The embedding, the last norm, and the cosine and sine of the position.
constexpr size_t kShared = 4;

struct Step {
  const Path& path;
  Tensors weights;
  Tensor keys;
  Tensor values;
  Tensor cos;
  Tensor signed_sin;
  int64_t used;
  double eps;

  // The tensors of one layer, two norms and then the seven matrices.
  Tensors layer(int64_t i) const {
    const size_t size = kNorms + kMatrices * path.tensors;
    return weights.slice(kShared + i * size, size);
  }

  Tensor norm(const Tensor& x, const Tensor& weight) const {
    return at::rms_norm(x, weight.sizes(), weight, eps);
  }

  Tensor linear(Tensors layer, Matrix matrix, const Tensor& x) const {
    const Tensors weight = layer.slice(kNorms + matrix * path.tensors, path.tensors);
    return path.call(x.flatten(0, 1), weight).unflatten(0, {x.size(0), x.size(1)});
  }

  Tensor rotate(const Tensor& x) const {
    const Tensor turned = x * cos;
    const Tensor swapped = x.roll(x.size(-1) / 2, -1);
    return at::addcmul(turned, swapped, signed_sin);
  }

  Tensor attention(Tensors layer, const Tensor& x, int64_t i) const {
    const int64_t heads = keys.size(2);
    const auto split = [&](Matrix matrix) {
      return linear(layer, matrix, x).unflatten(-1, {heads, -1}).transpose(1, 2);
    };
    Tensor q = split(kQuery);
    Tensor k = split(kKey);
    const Tensor v = split(kValue);
    q = rotate(q);
    k = rotate(k);
    const Tensor all_keys = keys.select(0, i);
    const Tensor all_values = values.select(0, i);
    all_keys.slice(2, used, used + 1).copy_(k);
    all_values.slice(2, used, used + 1).copy_(v);
    const Tensor y = at::scaled_dot_product_attention(
        q, all_keys.slice(2, 0, used + 1), all_values.slice(2, 0, used + 1));
    return linear(layer, kOutput, y.transpose(1, 2).flatten(2));
  }

  Tensor mlp(Tensors layer, const Tensor& x) const {
    const Tensor opened = at::silu(linear(layer, kGate, x));
    return linear(layer, kDown, opened * linear(layer, kUp, x));
  }

  Tensor next_token(const Tensor& tokens) const {
    const Tensor& embedding = weights[0];
    Tensor x = at::embedding(embedding, tokens);
    for (int64_t i = 0; i < keys.size(0); ++i) {
      x = x + attention(layer(i), norm(x, layer(i)[0]), i);
      x = x + mlp(layer(i), norm(x, layer(i)[1]));
    }
    const Tensor hidden = norm(x, weights[1]);
    return at::matmul(hidden.select(1, -1), embedding.t()).argmax(-1, /*keepdim=*/true);
  }
};

// Checks the arguments of a step and returns its path.
const Path& checked_path(
    std::string_view name,
    const Tensor& tokens,
    Tensors weights,
    const Tensor& keys,
    const Tensor& values,
    int64_t used) {
  const Path& path = find_path(name);
  TORCH_CHECK(keys.dim() == 5, "keys must have 5 dimensions, not ", keys.dim());
  TORCH_CHECK(values.dim() == 5, "values must have 5 dimensions, not ", values.dim());
  for (int64_t d = 0; d < 5; ++d) {
    TORCH_SYM_CHECK(
        values.sym_size(d).sym_eq(keys.sym_size(d)), "keys and values differ in dimension ", d);
  }
  const auto rows = keys.sym_size(1);
  TORCH_CHECK(tokens.dim() == 2, "tokens must have 2 dimensions, not ", tokens.dim());
  TORCH_SYM_CHECK(
      tokens.sym_size(0).sym_eq(rows), "a step takes one token for each of the ", rows, " rows");
  TORCH_SYM_CHECK(tokens.sym_size(1).sym_eq(1), "a step takes one token for each row");
  const auto layers = keys.sym_size(0);
  const auto in_a_layer = static_cast<int64_t>(kNorms + kMatrices * path.tensors);
  const auto expected = layers * in_a_layer + static_cast<int64_t>(kShared);
  TORCH_SYM_CHECK(
      expected.sym_eq(static_cast<int64_t>(weights.size())),
      name, " takes ", expected, " tensors for ", layers, " layers, not ", weights.size());
  TORCH_CHECK(used >= 0, "the cache cannot hold ", used, " tokens");
  for (const auto& room : {keys.sym_size(3), weights[2].sym_size(0), weights[3].sym_size(0)}) {
    TORCH_SYM_CHECK(room.sym_gt(used), used + 1, " positions do not fit into ", room);
  }
  return path;
}

Tensor next_token(
    std::string_view path,
    const Tensor& tokens,
    Tensors weights,
    const Tensor& keys,
    const Tensor& values,
    int64_t used,
    double eps) {
  const Step step{
      checked_path(path, tokens, weights, keys, values, used),
      weights,
      keys,
      values,
      weights[2].slice(0, used, used + 1),
      weights[3].slice(0, used, used + 1),
      used,
      eps};
  return step.next_token(tokens);
}

// The Meta kernel, for torch.compile and other callers that hold no data.
Tensor next_token_without_data(
    std::string_view path,
    const Tensor& tokens,
    Tensors weights,
    const Tensor& keys,
    const Tensor& values,
    int64_t used,
    double eps) {
  checked_path(path, tokens, weights, keys, values, used);
  return at::empty_symint({tokens.sym_size(0), 1}, tokens.options());
}

void empty_launches(int64_t launches) {
  TORCH_CHECK(launches >= 0 && launches <= 1000000, "between 0 and 1,000,000 launches");
  C10_CUDA_CHECK(
      qdk::launch_empty(static_cast<int>(launches), c10::cuda::getCurrentCUDAStream()));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(quantized_decode_kernels, m) {
  // `weights` holds the embedding, the last norm, the cosines and the signed sines. The tensors of
  // each layer follow, two norms and then those that the path stores for its seven matrices.
  m.def(
      "next_token(str path, Tensor tokens, Tensor[] weights, Tensor(a!) keys, Tensor(b!) values, "
      "int used, float eps) -> Tensor");
  m.def("empty_launches(int launches) -> ()", empty_launches);
}

TORCH_LIBRARY_IMPL(quantized_decode_kernels, CUDA, m) {
  m.impl("next_token", next_token);
}

TORCH_LIBRARY_IMPL(quantized_decode_kernels, Meta, m) {
  m.impl("next_token", next_token_without_data);
}
