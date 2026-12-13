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

// Stacked attention on the NNPA via zDNN, for the host-resident draft model.
//
// For each stack entry s (one KV head of one query row):
//   out[s] = softmax(q[s] @ kt[s] + mask[s]) @ v[s]
// with q (S, G, D) already scaled, kt (S, D, W), mask (S, W) an additive
// column bias, v (S, W, D) and out (S, G, D). G query heads share one KV head
// and one visible key range, so the mask is a per-column bias that
// zdnn_matmul_op adds for free. The K transpose happens on the host because
// zdnn_matmul_transpose_op needs NNPA_PARMBLKFORMAT_1 (z17).
//
// Stickified ZDNN_3DS tensors store each stack entry as one contiguous block
// laid out like a ZDNN_2D tensor, so every entry is (un)stickified on its own
// thread; see zdnn_linear.cpp for the layout.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

extern "C" {
#include <zdnn.h>
}

#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

constexpr int64_t kStickRows = 32;
constexpr int64_t kStickCols = 64;
constexpr int64_t kPageBytes = 4096;

#define ZDNN_ATTN_CHECK(call)                                                  \
  do {                                                                         \
    const zdnn_status status_ = (call);                                        \
    TORCH_CHECK(status_ == ZDNN_OK || status_ == ZDNN_ELEMENT_RANGE_VIOLATION, \
                "zDNN attention: " #call " failed: ",                          \
                zdnn_get_status_message(status_));                             \
  } while (0)

inline int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int64_t stick_bytes(int64_t rows, int64_t cols) {
  return div_up(rows, kStickRows) * div_up(cols, kStickCols) * kPageBytes;
}

struct ZTensor {
  zdnn_tensor_desc pre_desc;
  zdnn_tensor_desc desc;
  zdnn_ztensor zt;

  template <typename... Dims>
  ZTensor(zdnn_data_layouts layout, void* buffer, bool is_transformed,
          Dims... dims) {
    zdnn_init_pre_transformed_desc(layout, FP32, &pre_desc,
                                   static_cast<uint32_t>(dims)...);
    ZDNN_ATTN_CHECK(zdnn_generate_transformed_desc(&pre_desc, &desc));
    zdnn_init_ztensor(&pre_desc, &desc, &zt);
    zt.buffer_size = zdnn_getsize_ztensor(&desc);
    zt.buffer = buffer;
    zt.is_transformed = is_transformed;
  }
  ZTensor(const ZTensor&) = delete;
  ZTensor& operator=(const ZTensor&) = delete;
};

uint8_t* workspace(int64_t bytes) {
  struct Free {
    void operator()(void* p) const { std::free(p); }
  };
  thread_local std::unique_ptr<void, Free> buffer;
  thread_local int64_t capacity = 0;
  if (bytes > capacity) {
    buffer.reset();
    buffer.reset(std::aligned_alloc(kPageBytes, bytes));
    TORCH_CHECK(buffer, "zDNN attention: failed to allocate ", bytes, " bytes");
    capacity = bytes;
  }
  return static_cast<uint8_t*>(buffer.get());
}

// Stickify S row-major (rows, cols) fp32 blocks into a ZDNN_3DS buffer, or a
// ZDNN_2DS one when rows == 1.
void stickify(uint8_t* dst, const float* src, int64_t S, int64_t rows,
              int64_t cols) {
  const int64_t slice = stick_bytes(rows, cols);
  at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
    for (int64_t s = begin; s < end; ++s) {
      ZTensor z(ZDNN_2D, dst + s * slice, false, rows, cols);
      ZDNN_ATTN_CHECK(zdnn_transform_ztensor(
          &z.zt, const_cast<float*>(src + s * rows * cols)));
    }
  });
}

void unstickify(float* dst, uint8_t* src, int64_t S, int64_t rows,
                int64_t cols) {
  const int64_t slice = stick_bytes(rows, cols);
  at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
    for (int64_t s = begin; s < end; ++s) {
      ZTensor z(ZDNN_2D, src + s * slice, true, rows, cols);
      const zdnn_status status =
          zdnn_transform_origtensor(&z.zt, dst + s * rows * cols);
      if (status == ZDNN_CONVERT_FAILURE) {
        std::feclearexcept(FE_ALL_EXCEPT);
        TORCH_WARN_ONCE(
            "zDNN attention: output exceeded the host dtype range; the "
            "affected outputs are non-finite.");
        continue;
      }
      ZDNN_ATTN_CHECK(status);
    }
  });
}

}  // namespace

// q    : [S, G, D] fp32, pre-scaled
// kt   : [S, D, W] fp32
// v    : [S, W, D] fp32
// mask : [S, W]    fp32, 0 for visible keys, a large negative value otherwise
// return [S, G, D] fp32
at::Tensor zdnn_attention(const at::Tensor& q, const at::Tensor& kt,
                          const at::Tensor& v, const at::Tensor& mask) {
  TORCH_CHECK(zdnn_is_nnpa_installed(), "zDNN attention: NNPA is not available");
  for (const at::Tensor* t : {&q, &kt, &v, &mask}) {
    TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(),
                "zDNN attention: inputs must be contiguous fp32");
  }
  TORCH_CHECK(q.dim() == 3 && kt.dim() == 3 && v.dim() == 3 && mask.dim() == 2,
              "zDNN attention: expected q/kt/v 3D and mask 2D");
  const int64_t S = q.size(0);
  const int64_t G = q.size(1);
  const int64_t D = q.size(2);
  const int64_t W = kt.size(2);
  TORCH_CHECK(kt.size(0) == S && kt.size(1) == D, "zDNN attention: kt shape");
  TORCH_CHECK(v.size(0) == S && v.size(1) == W && v.size(2) == D,
              "zDNN attention: v shape");
  TORCH_CHECK(mask.size(0) == S && mask.size(1) == W,
              "zDNN attention: mask shape");

  at::Tensor out = at::empty({S, G, D}, q.options());
  if (S == 0) {
    return out;
  }

  const int64_t max_dim = zdnn_get_nnpa_max_dim_idx_size();
  const int64_t max_bytes = zdnn_get_nnpa_max_tensor_size();
  TORCH_CHECK(G <= max_dim && D <= max_dim && W <= max_dim,
              "zDNN attention: G=", G, ", D=", D, ", W=", W,
              " exceeds the NNPA maximum dimension index size ", max_dim);

  // Per stack entry, the stickified size of each operand.
  const int64_t q_slice = stick_bytes(G, D);
  const int64_t kt_slice = stick_bytes(D, W);
  const int64_t mask_slice = stick_bytes(1, W);
  const int64_t scores_slice = stick_bytes(G, W);
  const int64_t v_slice = stick_bytes(W, D);
  const int64_t zero_slice = stick_bytes(1, D);
  const int64_t widest = std::max({q_slice, kt_slice, scores_slice, v_slice});
  const int64_t chunk = std::min({S, max_dim, max_bytes / widest});
  TORCH_CHECK(chunk >= 1, "zDNN attention: W=", W, ", D=", D,
              " exceeds the NNPA maximum tensor size");

  const int64_t per_entry =
      q_slice + kt_slice + mask_slice + 2 * scores_slice + v_slice +
      zero_slice + q_slice;
  uint8_t* base = workspace(chunk * per_entry);
  uint8_t* q_buf = base;
  uint8_t* kt_buf = q_buf + chunk * q_slice;
  uint8_t* mask_buf = kt_buf + chunk * kt_slice;
  uint8_t* scores_buf = mask_buf + chunk * mask_slice;
  uint8_t* probs_buf = scores_buf + chunk * scores_slice;
  uint8_t* v_buf = probs_buf + chunk * scores_slice;
  uint8_t* zero_buf = v_buf + chunk * v_slice;
  uint8_t* out_buf = zero_buf + chunk * zero_slice;

  const std::vector<float> zeros(chunk * D, 0.0f);
  const float* q_ptr = q.data_ptr<float>();
  const float* kt_ptr = kt.data_ptr<float>();
  const float* v_ptr = v.data_ptr<float>();
  const float* mask_ptr = mask.data_ptr<float>();
  float* out_ptr = out.data_ptr<float>();

  for (int64_t s0 = 0; s0 < S; s0 += chunk) {
    const int64_t n = std::min(chunk, S - s0);
    stickify(q_buf, q_ptr + s0 * G * D, n, G, D);
    stickify(kt_buf, kt_ptr + s0 * D * W, n, D, W);
    stickify(mask_buf, mask_ptr + s0 * W, n, 1, W);
    stickify(v_buf, v_ptr + s0 * W * D, n, W, D);
    stickify(zero_buf, zeros.data(), n, 1, D);

    ZTensor zq(ZDNN_3DS, q_buf, true, n, G, D);
    ZTensor zkt(ZDNN_3DS, kt_buf, true, n, D, W);
    ZTensor zmask(ZDNN_2DS, mask_buf, true, n, W);
    ZTensor zscores(ZDNN_3DS, scores_buf, false, n, G, W);
    ZTensor zprobs(ZDNN_3DS, probs_buf, false, n, G, W);
    ZTensor zv(ZDNN_3DS, v_buf, true, n, W, D);
    ZTensor zzero(ZDNN_2DS, zero_buf, true, n, D);
    ZTensor zout(ZDNN_3DS, out_buf, false, n, G, D);
    // The per-entry stickify above assumes this layout; fail loudly if a
    // zDNN version ever pads stacked tensors differently.
    TORCH_CHECK(static_cast<int64_t>(zq.zt.buffer_size) == n * q_slice &&
                    static_cast<int64_t>(zkt.zt.buffer_size) == n * kt_slice &&
                    static_cast<int64_t>(zmask.zt.buffer_size) ==
                        n * mask_slice &&
                    static_cast<int64_t>(zv.zt.buffer_size) == n * v_slice &&
                    static_cast<int64_t>(zzero.zt.buffer_size) ==
                        n * zero_slice,
                "zDNN attention: unexpected stacked tensor size");

    ZDNN_ATTN_CHECK(zdnn_matmul_op(&zq.zt, &zkt.zt, &zmask.zt,
                                   MATMUL_OP_ADDITION, &zscores.zt));
    ZDNN_ATTN_CHECK(
        zdnn_softmax(&zscores.zt, nullptr, SOFTMAX_ACT_NONE, &zprobs.zt));
    ZDNN_ATTN_CHECK(zdnn_matmul_op(&zprobs.zt, &zv.zt, &zzero.zt,
                                   MATMUL_OP_ADDITION, &zout.zt));

    unstickify(out_ptr + s0 * G * D, out_buf, n, G, D);
  }
  return out;
}
