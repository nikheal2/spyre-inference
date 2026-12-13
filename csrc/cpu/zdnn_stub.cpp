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

// Builds where zDNN is unavailable still get an importable _C_ZDNN.

#include <torch/all.h>
#include <torch/library.h>

#include "core/registration.h"

namespace {
bool zdnn_is_available() { return false; }
}  // namespace

TORCH_LIBRARY(_spyre_zdnn, ops) {
  ops.def("zdnn_is_available() -> bool");
  ops.impl("zdnn_is_available", c10::DispatchKey::BackendSelect,
           &zdnn_is_available);
  ops.impl("zdnn_is_available", torch::kCPU, &zdnn_is_available);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
