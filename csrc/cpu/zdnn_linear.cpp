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
// Adapted from vLLM's csrc/cpu/zdnn-kernels/gemm.cpp
// (https://github.com/R3hankhan123/vllm/tree/zdnn-v2), Apache-2.0.

// Linear layers on the IBM Z Neural Network Processing Assist (NNPA) via zDNN.
//
// Mirrors the sgl-kernels convert_weight_packed / weight_packed_linear split:
// the weight is transposed and stickified to DLFLOAT16 once at load time, so
// each forward only stickifies the activation, issues one
// NNPA-MATMUL-OP-BCAST23, and unstickifies the result.
//
// NNPA data-layout-format 0 stores a (E4, E3, E2, E1) tensor as
// [E4][ceil(E1 / 64)][E3][ceil(E2 / 32) * 32][64] DLFLOAT16 elements, with
// every 32 x 64 tile filling one 4K page. Two consequences are used below:
//   - each E4 slice is a contiguous block, so the activation is split into
//     stacked M-slices that are stickified/unstickified in parallel;
//   - for a 2D (K, N) tensor each group of 64 columns is a contiguous block,
//     so the weight can be packed in parallel and split along N when N
//     exceeds the maximum dimension index size.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>


// Some packaged zdnn.h versions lack their own extern "C" guard.
extern "C" {
#include <zdnn.h>
}

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr int64_t kStickRows = 32;
constexpr int64_t kStickCols = 64;
constexpr int64_t kPageBytes = 4096;

#define ZDNN_CHECK(call)                                                       \
  do {                                                                         \
    const zdnn_status status_ = (call);                                        \
    TORCH_CHECK(status_ == ZDNN_OK || status_ == ZDNN_ELEMENT_RANGE_VIOLATION, \
                #call " failed: ", zdnn_get_status_message(status_));          \
  } while (0)

// Packing must not clamp a weight silently: the converted tensor is the only
// copy the forward reads, so an out-of-range value would corrupt the model.
#define ZDNN_CHECK_STRICT(call)                                                \
  do {                                                                         \
    const zdnn_status status_ = (call);                                        \
    TORCH_CHECK(status_ == ZDNN_OK, #call " failed: ",                         \
                zdnn_get_status_message(status_));                             \
  } while (0)

inline int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Bytes of a stickified (rows, cols) DLFLOAT16 matrix.
inline int64_t stick_bytes(int64_t rows, int64_t cols) {
  return div_up(rows, kStickRows) * div_up(cols, kStickCols) * kPageBytes;
}

struct NnpaLimits {
  int64_t max_dim;
  int64_t max_bytes;
};

const NnpaLimits& nnpa_limits() {
  static const NnpaLimits limits{
      static_cast<int64_t>(zdnn_get_nnpa_max_dim_idx_size()),
      static_cast<int64_t>(zdnn_get_nnpa_max_tensor_size())};
  return limits;
}

zdnn_data_types to_zdnn_type(at::ScalarType t) {
  switch (t) {
    case at::kBFloat16:
      return BFLOAT;
    case at::kHalf:
      return FP16;
    case at::kFloat:
      return FP32;
    default:
      TORCH_CHECK(false, "zDNN linear: unsupported dtype ", t);
  }
}

template <typename T>
bool all_in_dlf16_range(const T* x, int64_t n) {
  const float max = std::ldexp(1.0f + 510.0f / 512.0f, 32);
  for (int64_t i = 0; i < n; ++i) {
    if (!(std::abs(static_cast<float>(x[i])) <= max)) {
      return false;
    }
  }
  return true;
}

// zDNN fails to stickify NaN, Inf or out-of-range values, but has already
// written them as NINF, which the NNPA propagates to the output. Such inputs
// (e.g. uninitialized buffers in vLLM's profiling run) then give non-finite
// outputs like any GEMM, so only a failure on in-range data is an error.
void check_activation_stickify(zdnn_status status, const uint8_t* src,
                               int64_t n, zdnn_data_types type) {
  if (status == ZDNN_CONVERT_FAILURE) {
    bool in_range = true;
    switch (type) {
      case BFLOAT:
        in_range =
            all_in_dlf16_range(reinterpret_cast<const c10::BFloat16*>(src), n);
        break;
      case FP16:
        in_range =
            all_in_dlf16_range(reinterpret_cast<const c10::Half*>(src), n);
        break;
      default:
        in_range = all_in_dlf16_range(reinterpret_cast<const float*>(src), n);
    }
    if (!in_range) {
      TORCH_WARN_ONCE(
          "zDNN linear: input has NaN, Inf or values beyond the DLFLOAT16 "
          "range; the affected outputs are non-finite.");
      return;
    }
  }
  TORCH_CHECK(status == ZDNN_OK || status == ZDNN_ELEMENT_RANGE_VIOLATION,
              "zDNN linear: activation stickify failed: ",
              zdnn_get_status_message(status));
}

// Unstickifying writes every element, storing inf where a DLFLOAT16 value
// (NINF propagated from a non-finite input, or a result beyond fp16) does
// not fit the host dtype, then reports ZDNN_CONVERT_FAILURE. Those outputs
// are non-finite like any GEMM's, so only other failures are errors.
void check_output_unstick(zdnn_status status) {
  if (status == ZDNN_CONVERT_FAILURE) {
    std::feclearexcept(FE_ALL_EXCEPT);
    TORCH_WARN_ONCE(
        "zDNN linear: output exceeded the host dtype range; the affected "
        "outputs are non-finite.");
    return;
  }
  TORCH_CHECK(status == ZDNN_OK || status == ZDNN_ELEMENT_RANGE_VIOLATION,
              "zDNN linear: output unstickify failed: ",
              zdnn_get_status_message(status));
}

// A ztensor plus the descriptors it points to.
struct ZTensor {
  zdnn_tensor_desc pre_desc;
  zdnn_tensor_desc desc;
  zdnn_ztensor zt;

  template <typename... Dims>
  ZTensor(zdnn_data_layouts layout, zdnn_data_types type, void* buffer,
          bool is_transformed, Dims... dims) {
    zdnn_init_pre_transformed_desc(layout, type, &pre_desc,
                                   static_cast<uint32_t>(dims)...);
    ZDNN_CHECK(zdnn_generate_transformed_desc(&pre_desc, &desc));
    zdnn_init_ztensor(&pre_desc, &desc, &zt);
    zt.buffer_size = zdnn_getsize_ztensor(&desc);
    zt.buffer = buffer;
    zt.is_transformed = is_transformed;
  }
  ZTensor(const ZTensor&) = delete;
  ZTensor& operator=(const ZTensor&) = delete;
};

// Widest N chunk a single NNPA call can take for a (K, N) weight.
int64_t max_n_chunk(int64_t K) {
  const auto& limits = nnpa_limits();
  const int64_t by_dim = limits.max_dim / kStickCols * kStickCols;
  const int64_t by_size =
      limits.max_bytes / stick_bytes(K, kStickCols) * kStickCols;
  const int64_t n = std::min(by_dim, by_size);
  TORCH_CHECK(n >= kStickCols, "zDNN linear: K=", K, " exceeds NNPA limits");
  return n;
}

// Packed layout: stickified (K, N) weight followed by the stickified (N) bias.
int64_t packed_weight_bytes(int64_t N, int64_t K) {
  return stick_bytes(K, N) + stick_bytes(1, N);
}

uint8_t* aligned_workspace(int64_t bytes) {
  struct Free {
    void operator()(void* p) const { std::free(p); }
  };
  thread_local std::unique_ptr<void, Free> buffer;
  thread_local int64_t capacity = 0;
  if (bytes > capacity) {
    buffer.reset();
    buffer.reset(std::aligned_alloc(kPageBytes, bytes));
    TORCH_CHECK(buffer, "zDNN linear: failed to allocate ", bytes, " bytes");
    capacity = bytes;
  }
  return static_cast<uint8_t*>(buffer.get());
}

}  // namespace

bool zdnn_is_available() { return zdnn_is_nnpa_installed(); }

namespace {

// weight : [N, K]
// bias   : [N]
// scale  : optional [K] per-input-channel multiplier folded into the weight
// return : uint8 [packed_weight_bytes(N, K)], 4K aligned
at::Tensor convert_weight_packed_impl(
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale) {
  TORCH_CHECK(zdnn_is_nnpa_installed(), "zDNN linear: NNPA is not available");
  TORCH_CHECK(weight.dim() == 2, "zDNN linear: weight must be 2D");
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  TORCH_CHECK(K <= nnpa_limits().max_dim, "zDNN linear: K=", K,
              " exceeds the NNPA maximum dimension index size ",
              nnpa_limits().max_dim);
  const zdnn_data_types type = to_zdnn_type(weight.scalar_type());
  const int64_t n_chunk = max_n_chunk(K);

  const at::Tensor b = bias.has_value()
                           ? bias->to(weight.scalar_type()).contiguous()
                           : at::zeros({N}, weight.options());
  TORCH_CHECK(b.numel() == N, "zDNN linear: bias must have N elements");

  const int64_t total = packed_weight_bytes(N, K);
  void* raw = std::aligned_alloc(kPageBytes, total);
  TORCH_CHECK(raw, "zDNN linear: failed to allocate ", total, " bytes");
  at::Tensor packed = at::from_blob(
      raw, {total}, [](void* p) { std::free(p); },
      at::TensorOptions().dtype(at::kByte));
  uint8_t* w_base = packed.data_ptr<uint8_t>();
  uint8_t* b_base = w_base + stick_bytes(K, N);

  const int64_t col_groups = div_up(N, kStickCols);
  const int64_t groups_per_chunk = n_chunk / kStickCols;
  at::parallel_for(0, col_groups, 1, [&](int64_t begin, int64_t end) {
    for (int64_t g = begin; g < end; g += groups_per_chunk) {
      const int64_t n0 = g * kStickCols;
      const int64_t n = std::min({n_chunk, (end - g) * kStickCols, N - n0});
      at::Tensor w = weight.narrow(0, n0, n).t().contiguous();
      if (scale.has_value()) {
        // Fold a preceding RMSNorm's per-channel scale into the weight so the
        // forward only needs the per-row 1/rms factor.
        w = (w.to(at::kFloat) * scale->to(at::kFloat).unsqueeze(1))
                .to(weight.scalar_type())
                .contiguous();
      }
      ZTensor zw(ZDNN_2D, type, w_base + g * stick_bytes(K, kStickCols), false,
                 K, n);
      TORCH_CHECK(static_cast<int64_t>(zw.zt.buffer_size) == stick_bytes(K, n),
                  "zDNN linear: unexpected stickified weight size");
      ZDNN_CHECK_STRICT(zdnn_transform_ztensor(&zw.zt, w.data_ptr()));

      const at::Tensor bn = b.narrow(0, n0, n).contiguous();
      ZTensor zb(ZDNN_1D, type, b_base + g * kPageBytes, false, n);
      ZDNN_CHECK_STRICT(zdnn_transform_ztensor(&zb.zt, bn.data_ptr()));
    }
  });
  return packed;
}

// Shared checks for a packed-weight GEMM writing ``out`` of width ``out_cols``
// (equal to N for the plain paths, N/2 for the gated path).
void check_linear_inputs(const at::Tensor& out, const at::Tensor& mat1,
                         const at::Tensor& packed, int64_t N, int64_t out_cols) {
  TORCH_CHECK(mat1.dim() == 2 && out.dim() == 2,
              "zDNN linear: mat1 and out must be 2D");
  TORCH_CHECK(mat1.stride(-1) == 1 && out.stride(-1) == 1,
              "zDNN linear: last dim of mat1 and out must be contiguous");
  TORCH_CHECK(out.scalar_type() == mat1.scalar_type(),
              "zDNN linear: out and mat1 must share a dtype");
  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  TORCH_CHECK(out.size(0) == M && out.size(1) == out_cols,
              "zDNN linear: out must be [M, ", out_cols, "]");
  TORCH_CHECK(packed.numel() == packed_weight_bytes(N, K),
              "zDNN linear: packed weight does not match N=", N, ", K=", K);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(packed.data_ptr()) % kPageBytes == 0,
              "zDNN linear: packed weight must be 4K aligned");
}

struct SlicePlan {
  int64_t rows;
  int64_t num_slices;
  int64_t slices_per_call;
  int64_t a_slice_bytes;
  int64_t a_bytes;
};

// Slice M into stacked row blocks: one per thread, each a multiple of the
// 32-row stick height and within the NNPA dimension/size limits. ``width`` is
// the widest per-issue output block.
SlicePlan plan_slices(int64_t M, int64_t K, int64_t width) {
  const auto& limits = nnpa_limits();
  const int64_t max_rows =
      std::min(limits.max_dim, limits.max_bytes /
                                   std::max(stick_bytes(kStickRows, K),
                                            stick_bytes(kStickRows, width)) *
                                   kStickRows) /
      kStickRows * kStickRows;
  TORCH_CHECK(max_rows >= kStickRows, "zDNN linear: shape exceeds NNPA limits");
  SlicePlan p;
  p.rows = std::min(
      max_rows, div_up(div_up(M, at::get_num_threads()), kStickRows) * kStickRows);
  p.num_slices = div_up(M, p.rows);
  p.a_slice_bytes = stick_bytes(p.rows, K);
  p.slices_per_call = std::min(
      {p.num_slices, limits.max_dim,
       limits.max_bytes / std::max(p.a_slice_bytes, stick_bytes(p.rows, width))});
  p.a_bytes = p.slices_per_call * p.a_slice_bytes;
  return p;
}

// Stickifies activation slices [s0, s0+S) into a_buf, padding a slice's tail
// rows with zeros when it runs past M.
void stickify_slices(int64_t s0, int64_t S, const SlicePlan& p, int64_t M,
                     int64_t K, int64_t elem, int64_t x_row_bytes,
                     const uint8_t* x_ptr, uint8_t* a_buf,
                     zdnn_data_types type) {
  at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
    std::vector<uint8_t> padded;
    for (int64_t s = begin; s < end; ++s) {
      const int64_t r0 = (s0 + s) * p.rows;
      const int64_t r = std::min(p.rows, M - r0);
      const uint8_t* src = x_ptr + r0 * x_row_bytes;
      if (r < p.rows || x_row_bytes != K * elem) {
        padded.assign(p.rows * K * elem, 0);
        for (int64_t i = 0; i < r; ++i) {
          std::memcpy(padded.data() + i * K * elem, src + i * x_row_bytes,
                      K * elem);
        }
        src = padded.data();
      }
      ZTensor za(ZDNN_2D, type, a_buf + s * p.a_slice_bytes, false, p.rows, K);
      check_activation_stickify(
          zdnn_transform_ztensor(&za.zt, const_cast<uint8_t*>(src)), src,
          p.rows * K, type);
    }
  });
}

template <typename T>
void row_inv_rms_typed(const T* x, int64_t M, int64_t K, int64_t stride,
                       double eps, float* out) {
  at::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const T* row = x + i * stride;
      double ss = 0.0;
      for (int64_t j = 0; j < K; ++j) {
        const double v = static_cast<double>(static_cast<float>(row[j]));
        ss += v * v;
      }
      out[i] = static_cast<float>(1.0 / std::sqrt(ss / double(K) + eps));
    }
  });
}

// Per-row 1/rms(eps) of mat1, the factor an RMSNorm whose per-channel scale was
// folded into the weight still applies. Avoids ATen ops so it is callable from
// any thread, and reads mat1 directly through its row stride.
std::vector<float> row_inv_rms(const at::Tensor& mat1, double eps) {
  const int64_t M = mat1.size(0), K = mat1.size(1);
  const int64_t stride = mat1.stride(0);
  std::vector<float> out(M);
  switch (mat1.scalar_type()) {
    case at::kHalf:
      row_inv_rms_typed(reinterpret_cast<const c10::Half*>(mat1.data_ptr()), M,
                        K, stride, eps, out.data());
      break;
    case at::kBFloat16:
      row_inv_rms_typed(
          reinterpret_cast<const c10::BFloat16*>(mat1.data_ptr()), M, K, stride,
          eps, out.data());
      break;
    default:
      row_inv_rms_typed(reinterpret_cast<const float*>(mat1.data_ptr()), M, K,
                        stride, eps, out.data());
  }
  return out;
}

template <typename T>
void epi_scale_cols(const uint8_t* src, uint8_t* dst, int64_t r, int64_t n,
                    int64_t c0, int64_t c1, const float* inv,
                    int64_t dst_row_bytes) {
  const T* s = reinterpret_cast<const T*>(src);
  T* d = reinterpret_cast<T*>(dst);
  const int64_t dstride = dst_row_bytes / static_cast<int64_t>(sizeof(T));
  for (int64_t i = 0; i < r; ++i) {
    const float k = inv[i];
    for (int64_t j = c0; j < c1; ++j) {
      d[i * dstride + j] = static_cast<T>(static_cast<float>(s[i * n + j]) * k);
    }
  }
}

void epi_scale(const uint8_t* src, uint8_t* dst, int64_t r, int64_t n, int64_t c0,
               int64_t c1, const float* inv, at::ScalarType dt,
               int64_t dst_row_bytes) {
  switch (dt) {
    case at::kHalf:
      epi_scale_cols<c10::Half>(src, dst, r, n, c0, c1, inv, dst_row_bytes);
      break;
    case at::kBFloat16:
      epi_scale_cols<c10::BFloat16>(src, dst, r, n, c0, c1, inv, dst_row_bytes);
      break;
    default:
      epi_scale_cols<float>(src, dst, r, n, c0, c1, inv, dst_row_bytes);
  }
}

template <typename T>
void epi_gate_cols(const uint8_t* gsrc, const uint8_t* usrc, uint8_t* dst,
                   int64_t r, int64_t n, int64_t c0, int64_t c1,
                   const float* inv, int64_t dst_row_bytes) {
  const T* g = reinterpret_cast<const T*>(gsrc);
  const T* u = reinterpret_cast<const T*>(usrc);
  T* d = reinterpret_cast<T*>(dst);
  const int64_t dstride = dst_row_bytes / static_cast<int64_t>(sizeof(T));
  for (int64_t i = 0; i < r; ++i) {
    const float k = inv[i];
    for (int64_t j = c0; j < c1; ++j) {
      const float gv = static_cast<float>(g[i * n + j]) * k;
      const float uv = static_cast<float>(u[i * n + j]) * k;
      d[i * dstride + j] = static_cast<T>(gv / (1.0f + std::exp(-gv)) * uv);
    }
  }
}

void epi_gate(const uint8_t* gsrc, const uint8_t* usrc, uint8_t* dst, int64_t r,
              int64_t n, int64_t c0, int64_t c1, const float* inv,
              at::ScalarType dt, int64_t dst_row_bytes) {
  switch (dt) {
    case at::kHalf:
      epi_gate_cols<c10::Half>(gsrc, usrc, dst, r, n, c0, c1, inv,
                               dst_row_bytes);
      break;
    case at::kBFloat16:
      epi_gate_cols<c10::BFloat16>(gsrc, usrc, dst, r, n, c0, c1, inv,
                                   dst_row_bytes);
      break;
    default:
      epi_gate_cols<float>(gsrc, usrc, dst, r, n, c0, c1, inv, dst_row_bytes);
  }
}

// Applies the folded-RMSNorm / SiLU-gate epilogue to the unstickified slices in
// ``buf`` (and ``ubuf`` for the gated path). Each slice is [rows, n]; columns
// are split into 256-wide tiles so the epilogue spreads across every thread
// even when there is a single 32-row slice (decode batches).
void run_epilogue(const uint8_t* buf, const uint8_t* ubuf, uint8_t* out_ptr,
                  int64_t s0, int64_t S, int64_t rows, int64_t M, int64_t n,
                  int64_t n0, int64_t elem, int64_t out_row_bytes,
                  const float* inv, at::ScalarType dt, bool gated) {
  constexpr int64_t kTile = 256;
  const int64_t ctiles = div_up(n, kTile);
  at::parallel_for(0, S * ctiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int64_t s = t / ctiles;
      const int64_t c0 = (t - s * ctiles) * kTile;
      const int64_t c1 = std::min(c0 + kTile, n);
      const int64_t r0 = (s0 + s) * rows;
      const int64_t r = std::min(rows, M - r0);
      const uint8_t* sp = buf + s * rows * n * elem;
      uint8_t* dst = out_ptr + r0 * out_row_bytes + n0 * elem;
      if (gated) {
        const uint8_t* up = ubuf + s * rows * n * elem;
        epi_gate(sp, up, dst, r, n, c0, c1, inv + r0, dt, out_row_bytes);
      } else {
        epi_scale(sp, dst, r, n, c0, c1, inv + r0, dt, out_row_bytes);
      }
    }
  });
}

// Shared GEMM: out = mat1 @ Wᵀ + b. When ``inv_rms`` is non-null each output
// row is multiplied by inv_rms[row] during the unstick (the per-row factor of
// an RMSNorm whose per-channel scale was folded into the weight at pack time).
void linear_core(const at::Tensor& out, const at::Tensor& mat1,
                 const at::Tensor& packed, int64_t N, const float* inv_rms) {
  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  const zdnn_data_types type = to_zdnn_type(mat1.scalar_type());
  const int64_t n_chunk = std::min(max_n_chunk(K), N);
  const SlicePlan p = plan_slices(M, K, n_chunk);
  uint8_t* w_base = static_cast<uint8_t*>(packed.data_ptr());
  uint8_t* b_base = w_base + stick_bytes(K, N);
  const int64_t elem = mat1.element_size();
  const int64_t o_bytes = p.slices_per_call * stick_bytes(p.rows, n_chunk);
  const int64_t n_bytes =
      inv_rms != nullptr ? p.slices_per_call * p.rows * n_chunk * elem : 0;
  uint8_t* a_buf = aligned_workspace(p.a_bytes + o_bytes + n_bytes);
  uint8_t* o_buf = a_buf + p.a_bytes;
  uint8_t* n_buf = o_buf + o_bytes;
  const uint8_t* x_ptr = static_cast<const uint8_t*>(mat1.data_ptr());
  const int64_t x_row_bytes = mat1.stride(0) * elem;
  uint8_t* out_ptr = static_cast<uint8_t*>(out.data_ptr());
  const int64_t out_row_bytes = out.stride(0) * elem;

  for (int64_t s0 = 0; s0 < p.num_slices; s0 += p.slices_per_call) {
    const int64_t S = std::min(p.slices_per_call, p.num_slices - s0);
    stickify_slices(s0, S, p, M, K, elem, x_row_bytes, x_ptr, a_buf, type);

    ZTensor za(ZDNN_3DS, type, a_buf, true, S, p.rows, K);
    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t n = std::min(n_chunk, N - n0);
      const int64_t g = n0 / kStickCols;
      ZTensor zw(ZDNN_2D, type, w_base + g * stick_bytes(K, kStickCols), true,
                 K, n);
      ZTensor zb(ZDNN_1D, type, b_base + g * kPageBytes, true, n);
      ZTensor zo(ZDNN_3DS, type, o_buf, false, S, p.rows, n);
      ZDNN_CHECK(zdnn_matmul_bcast_op(&za.zt, &zw.zt, &zb.zt,
                                      MATMUL_BCAST_OP_ADDITION, &zo.zt));

      const int64_t o_slice_bytes = stick_bytes(p.rows, n);
      // Worker threads do not inherit InferenceMode, so ATen ops on the
      // caller's tensors are avoided inside parallel regions.
      at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
        std::vector<uint8_t> dst;
        for (int64_t s = begin; s < end; ++s) {
          const int64_t r0 = (s0 + s) * p.rows;
          const int64_t r = std::min(p.rows, M - r0);
          ZTensor zs(ZDNN_2D, type, o_buf + s * o_slice_bytes, true, p.rows, n);
          uint8_t* slot =
              inv_rms != nullptr ? n_buf + s * p.rows * n * elem : nullptr;
          if (inv_rms == nullptr && r == p.rows && n * elem == out_row_bytes) {
            check_output_unstick(zdnn_transform_origtensor(
                &zs.zt, out_ptr + r0 * out_row_bytes + n0 * elem));
            continue;
          }
          uint8_t* dest = slot;
          if (dest == nullptr) {
            dst.resize(p.rows * n * elem);
            dest = dst.data();
          }
          check_output_unstick(zdnn_transform_origtensor(&zs.zt, dest));
          if (inv_rms == nullptr) {
            uint8_t* out_rows = out_ptr + r0 * out_row_bytes + n0 * elem;
            for (int64_t i = 0; i < r; ++i) {
              std::memcpy(out_rows + i * out_row_bytes,
                          dest + i * n * elem, n * elem);
            }
          }
        }
      });
      if (inv_rms != nullptr) {
        run_epilogue(n_buf, nullptr, out_ptr, s0, S, p.rows, M, n, n0, elem,
                     out_row_bytes, inv_rms, mat1.scalar_type(), false);
      }
    }
  }
}

// Gated MLP epilogue: the weight is [2H, K] with the gate in rows [0, H) and the
// up projection in [H, 2H); out[m, i] = silu(gate[m, i]) * up[m, i], each
// pre-activation scaled by the folded RMSNorm's per-row 1/rms. Issuing the two
// halves per column block keeps only a single [rows, n] temp, never the [M, 2H]
// pre-activation.
void gated_impl(const at::Tensor& out, const at::Tensor& mat1,
                const at::Tensor& packed, int64_t N, double eps) {
  TORCH_CHECK(N % 2 == 0, "zDNN linear: gated N must be even");
  const int64_t half = N / 2;
  check_linear_inputs(out, mat1, packed, N, half);
  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  if (M == 0) {
    return;
  }
  const zdnn_data_types type = to_zdnn_type(mat1.scalar_type());
  const int64_t n_chunk = std::min(max_n_chunk(K), half);
  const SlicePlan p = plan_slices(M, K, n_chunk);
  uint8_t* w_base = static_cast<uint8_t*>(packed.data_ptr());
  uint8_t* b_base = w_base + stick_bytes(K, N);
  const int64_t elem = mat1.element_size();
  const int64_t o_bytes = p.slices_per_call * stick_bytes(p.rows, n_chunk);
  const int64_t g_bytes = p.slices_per_call * p.rows * n_chunk * elem;
  uint8_t* a_buf = aligned_workspace(p.a_bytes + o_bytes + 2 * g_bytes);
  uint8_t* o_buf = a_buf + p.a_bytes;
  uint8_t* g_buf = o_buf + o_bytes;
  uint8_t* u_buf = g_buf + g_bytes;
  const uint8_t* x_ptr = static_cast<const uint8_t*>(mat1.data_ptr());
  const int64_t x_row_bytes = mat1.stride(0) * elem;
  uint8_t* out_ptr = static_cast<uint8_t*>(out.data_ptr());
  const int64_t out_row_bytes = out.stride(0) * elem;
  const std::vector<float> inv = row_inv_rms(mat1, eps);

  for (int64_t s0 = 0; s0 < p.num_slices; s0 += p.slices_per_call) {
    const int64_t S = std::min(p.slices_per_call, p.num_slices - s0);
    stickify_slices(s0, S, p, M, K, elem, x_row_bytes, x_ptr, a_buf, type);
    ZTensor za(ZDNN_3DS, type, a_buf, true, S, p.rows, K);

    for (int64_t i0 = 0; i0 < half; i0 += n_chunk) {
      const int64_t n = std::min(n_chunk, half - i0);
      const int64_t gg = i0 / kStickCols;
      const int64_t gu = (half + i0) / kStickCols;
      ZTensor zo(ZDNN_3DS, type, o_buf, false, S, p.rows, n);
      const int64_t o_slice_bytes = stick_bytes(p.rows, n);
      const int64_t s_stride = p.rows * n * elem;

      ZTensor zwg(ZDNN_2D, type, w_base + gg * stick_bytes(K, kStickCols), true,
                  K, n);
      ZTensor zbg(ZDNN_1D, type, b_base + gg * kPageBytes, true, n);
      ZDNN_CHECK(zdnn_matmul_bcast_op(&za.zt, &zwg.zt, &zbg.zt,
                                      MATMUL_BCAST_OP_ADDITION, &zo.zt));
      at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
        for (int64_t s = begin; s < end; ++s) {
          ZTensor zs(ZDNN_2D, type, o_buf + s * o_slice_bytes, true, p.rows, n);
          check_output_unstick(
              zdnn_transform_origtensor(&zs.zt, g_buf + s * s_stride));
        }
      });

      ZTensor zwu(ZDNN_2D, type, w_base + gu * stick_bytes(K, kStickCols), true,
                  K, n);
      ZTensor zbu(ZDNN_1D, type, b_base + gu * kPageBytes, true, n);
      ZDNN_CHECK(zdnn_matmul_bcast_op(&za.zt, &zwu.zt, &zbu.zt,
                                      MATMUL_BCAST_OP_ADDITION, &zo.zt));
      at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
        for (int64_t s = begin; s < end; ++s) {
          ZTensor zs(ZDNN_2D, type, o_buf + s * o_slice_bytes, true, p.rows, n);
          check_output_unstick(
              zdnn_transform_origtensor(&zs.zt, u_buf + s * s_stride));
        }
      });
      run_epilogue(g_buf, u_buf, out_ptr, s0, S, p.rows, M, n, i0, elem,
                   out_row_bytes, inv.data(), mat1.scalar_type(), true);
    }
  }
}

}  // namespace

at::Tensor zdnn_convert_weight_packed(const at::Tensor& weight,
                                      const std::optional<at::Tensor>& bias) {
  return convert_weight_packed_impl(weight, bias, std::nullopt);
}

at::Tensor zdnn_convert_weight_packed_scaled(
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    const at::Tensor& scale) {
  return convert_weight_packed_impl(weight, bias, scale);
}

// out    : [M, N]
// mat1   : [M, K]
// packed : zdnn_convert_weight_packed(weight [N, K], bias)
void zdnn_weight_packed_linear(at::Tensor& out, const at::Tensor& mat1,
                               const at::Tensor& packed, int64_t N) {
  check_linear_inputs(out, mat1, packed, N, N);
  if (mat1.size(0) == 0) {
    return;
  }
  linear_core(out, mat1, packed, N, nullptr);
}

// mat1 is the raw (un-normalized) input; ``packed`` was packed by
// zdnn_convert_weight_packed_scaled with the RMSNorm's per-channel weight.
void zdnn_weight_packed_linear_normed(at::Tensor& out, const at::Tensor& mat1,
                                      const at::Tensor& packed, int64_t N,
                                      double eps) {
  check_linear_inputs(out, mat1, packed, N, N);
  if (mat1.size(0) == 0) {
    return;
  }
  const std::vector<float> inv = row_inv_rms(mat1, eps);
  linear_core(out, mat1, packed, N, inv.data());
}

// out : [M, N/2]; mat1 and packed as for the normed variant.
void zdnn_weight_packed_linear_gated(at::Tensor& out, const at::Tensor& mat1,
                                     const at::Tensor& packed, int64_t N,
                                     double eps) {
  gated_impl(out, mat1, packed, N, eps);
}
