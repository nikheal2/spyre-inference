// Copyright 2026 The Spyre-Inference Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Kept in its own extension so a host without libzdnn can still import _C.

#include <optional>

#include <torch/all.h>
#include <torch/library.h>

#include "core/registration.h"

bool zdnn_is_available();
at::Tensor zdnn_convert_weight_packed(const at::Tensor& weight,
                                      const std::optional<at::Tensor>& bias);
at::Tensor zdnn_convert_weight_packed_scaled(
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    const at::Tensor& scale);
void zdnn_weight_packed_linear(at::Tensor& out, const at::Tensor& mat1,
                               const at::Tensor& packed, int64_t N);
void zdnn_weight_packed_linear_normed(at::Tensor& out, const at::Tensor& mat1,
                                      const at::Tensor& packed, int64_t N,
                                      double eps);
void zdnn_weight_packed_linear_gated(at::Tensor& out, const at::Tensor& mat1,
                                     const at::Tensor& packed, int64_t N,
                                     double eps);
at::Tensor zdnn_attention(const at::Tensor& q, const at::Tensor& kt,
                          const at::Tensor& v, const at::Tensor& mask);

TORCH_LIBRARY(_spyre_zdnn, ops) {
  ops.def("zdnn_is_available() -> bool");
  ops.impl("zdnn_is_available", c10::DispatchKey::BackendSelect,
           &zdnn_is_available);
  ops.impl("zdnn_is_available", torch::kCPU, &zdnn_is_available);
  ops.def("zdnn_convert_weight_packed(Tensor weight, Tensor? bias) -> Tensor");
  ops.impl("zdnn_convert_weight_packed", torch::kCPU,
           &zdnn_convert_weight_packed);
  ops.def(
      "zdnn_convert_weight_packed_scaled(Tensor weight, Tensor? bias, "
      "Tensor scale) -> Tensor");
  ops.impl("zdnn_convert_weight_packed_scaled", torch::kCPU,
           &zdnn_convert_weight_packed_scaled);
  ops.def(
      "zdnn_weight_packed_linear(Tensor(a0!) out, Tensor mat1, Tensor packed, "
      "int N) -> ()");
  ops.impl("zdnn_weight_packed_linear", torch::kCPU,
           &zdnn_weight_packed_linear);
  ops.def(
      "zdnn_weight_packed_linear_normed(Tensor(a0!) out, Tensor mat1, "
      "Tensor packed, int N, float eps) -> ()");
  ops.impl("zdnn_weight_packed_linear_normed", torch::kCPU,
           &zdnn_weight_packed_linear_normed);
  ops.def(
      "zdnn_weight_packed_linear_gated(Tensor(a0!) out, Tensor mat1, "
      "Tensor packed, int N, float eps) -> ()");
  ops.impl("zdnn_weight_packed_linear_gated", torch::kCPU,
           &zdnn_weight_packed_linear_gated);
  ops.def("zdnn_attention(Tensor q, Tensor kt, Tensor v, Tensor mask) -> Tensor");
  ops.impl("zdnn_attention", torch::kCPU, &zdnn_attention);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
