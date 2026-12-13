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
//
// Portions adapted from vLLM (https://github.com/vllm-project/vllm),
// Copyright contributors to the vLLM project, Apache-2.0.

// Minimal cpu_utils surface for the zDNN micro-kernel. spyre-inference keeps
// only FP32Vec16, so the reduced-precision specializations vLLM defines are
// omitted; the zDNN kernel stores half/bfloat16 results through FP32 vectors.
#ifndef CPU_UTILS_HPP
#define CPU_UTILS_HPP

#include "cpu/cpu_types.hpp"

namespace cpu_utils {

enum class ISA { AMX, VEC, RVV, NEON, VSX };

template <typename T>
struct VecTypeTrait {
  using vec_t = void;
};

template <>
struct VecTypeTrait<float> {
  using vec_t = vec_op::FP32Vec16;
};

}  // namespace cpu_utils

#endif
