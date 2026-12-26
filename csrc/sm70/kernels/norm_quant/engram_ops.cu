// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 int8 Row Table (Engram) Prepare / Inject SM70 Kernels.
// Rows are [little-endian F32 scale][96 signed int8 bytes], 100 B per row.
// All math runs in FP32; outputs / residuals are FP16. Zero local-memory spill.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

constexpr int kEngramHeads = 16;
constexpr int kEngramDim = 96;
constexpr int kEngramRowBytes = 100;
constexpr float kEngramEps = 1.1920929e-7f;

// Little-endian F32 load that is safe at any byte alignment.
__device__ __forceinline__ float load_f32_le(const uint8_t* p) {
  const uint32_t b = static_cast<uint32_t>(p[0]) |
                     (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) |
                     (static_cast<uint32_t>(p[3]) << 24);
  return __uint_as_float(b);
}

__global__ __launch_bounds__(128, 4) void engram_prepare_rows_kernel(
    const uint8_t* __restrict__ raw_rows, const half* __restrict__ head_norms,
    const int32_t* __restrict__ token_valid, half* __restrict__ out,
    int32_t num_tokens) {
  __shared__ float s_red[4];
  const int32_t total = num_tokens * kEngramHeads;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t r = static_cast<int32_t>(blockIdx.x); r < total; r += stride) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t tok = r / kEngramHeads;
    const int32_t head = r - tok * kEngramHeads;
    const uint8_t* row = raw_rows + static_cast<size_t>(r) * kEngramRowBytes;
    const float sc = load_f32_le(row);
    const float valid = (__ldg(token_valid + tok) != 0) ? 1.0f : 0.0f;
    float ss = 0.0f;
    for (int32_t d = tid; d < kEngramDim; d += 128) {
      const float v =
          static_cast<float>(static_cast<int8_t>(row[4 + d])) * sc;
      ss = fmaf(v, v, ss);
    }
    const float total_ss = block_reduce_sum<4>(ss, s_red);
    const float inv_rms =
        rsqrtf(total_ss / static_cast<float>(kEngramDim) + kEngramEps);
    const half* hw = head_norms + static_cast<size_t>(head) * kEngramDim;
    half* o = out + static_cast<size_t>(r) * kEngramDim;
    for (int32_t d = tid; d < kEngramDim; d += 128) {
      const float v =
          static_cast<float>(static_cast<int8_t>(row[4 + d])) * sc;
      o[d] = __float2half_rn(v * inv_rms * __half2float(__ldg(hw + d)) * valid);
    }
  }
}

// Block reduction of kCount independent per-thread sums (256 threads).
template <int kCount, int kMax>
__device__ __forceinline__ void block_reduce_many(float (&vals)[kCount],
                                                  float (&s_warp)[8][kMax],
                                                  float (&s_tot)[kMax]) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
#pragma unroll
  for (int j = 0; j < kCount; ++j) {
    vals[j] = warp_reduce_sum(vals[j]);
  }
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < kCount; ++j) s_warp[warp][j] = vals[j];
  }
  __syncthreads();
  if (static_cast<int32_t>(threadIdx.x) < kCount) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_warp[w][threadIdx.x];
    s_tot[threadIdx.x] = total;
  }
  __syncthreads();
}

__global__ __launch_bounds__(256, 2) void engram_inject_kernel(
    half* __restrict__ x_inout, const half* __restrict__ kv,
    const half* __restrict__ norm_key, const half* __restrict__ norm_query,
    const half* __restrict__ pre_gamma, const half* __restrict__ per_hc_scales,
    const float* __restrict__ token_valid, int32_t num_tokens,
    int32_t hidden_size, float norm_eps) {
  constexpr int HC = 4;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  if (!(__ldg(token_valid + tok) > 0.0f)) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  half* x_tok = x_inout + static_cast<size_t>(tok) * HC * hidden_size;
  const half* kv_tok = kv + static_cast<size_t>(tok) * (HC + 1) * hidden_size;

  __shared__ float s_warp[8][10];
  __shared__ float s_tot[10];
  __shared__ float s_inv_x[HC];
  __shared__ float s_inv_k[HC];
  __shared__ float s_inv_v;
  __shared__ float s_gate[HC];

  // [0..3] sum x^2, [4..7] sum key^2, [8] sum value^2 (index 9 unused).
  float red[10] = {};
  for (int32_t d = tid; d < hidden_size; d += 256) {
    const int64_t vd = static_cast<int64_t>(d);
    const float vv = __half2float(__ldg(kv_tok + HC * hidden_size + vd));
    red[8] = fmaf(vv, vv, red[8]);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      const float xv = __half2float(__ldg(x_tok + c * hidden_size + vd));
      const float kvv = __half2float(__ldg(kv_tok + c * hidden_size + vd));
      red[c] = fmaf(xv, xv, red[c]);
      red[4 + c] = fmaf(kvv, kvv, red[4 + c]);
    }
  }
  block_reduce_many<10, 10>(red, s_warp, s_tot);
  const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
  if (tid == 0) s_inv_v = rsqrtf(s_tot[8] * inv_hidden + norm_eps);
  if (tid < HC) {
    s_inv_x[tid] = rsqrtf(s_tot[tid] * inv_hidden + norm_eps);
    s_inv_k[tid] = rsqrtf(s_tot[4 + tid] * inv_hidden + norm_eps);
  }
  __syncthreads();

  // dot[c] = sum_d rms(x_c) * rms(key_c) * norm_key[c] * norm_query[c]
  float dot[4] = {};
  for (int32_t d = tid; d < hidden_size; d += 256) {
    const int64_t vd = static_cast<int64_t>(d);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      const float xr =
          __half2float(__ldg(x_tok + c * hidden_size + vd)) * s_inv_x[c];
      const float kr =
          __half2float(__ldg(kv_tok + c * hidden_size + vd)) * s_inv_k[c];
      const float eg =
          __half2float(__ldg(norm_key + c * hidden_size + vd)) *
          __half2float(__ldg(norm_query + c * hidden_size + vd));
      dot[c] = fmaf(xr * kr, eg, dot[c]);
    }
  }
  {
    float wrapped[4] = {dot[0], dot[1], dot[2], dot[3]};
    block_reduce_many<4, 10>(wrapped, s_warp, s_tot);
    if (tid < HC) {
      const float band =
          s_tot[tid] / sqrtf(static_cast<float>(hidden_size));
      const float mag = sqrtf(fmaxf(fabsf(band), 1.0e-6f));
      s_gate[tid] = sigmoid_f32(band < 0.0f ? -mag : mag);
    }
  }
  __syncthreads();

  for (int32_t d = tid; d < hidden_size; d += 256) {
    const int64_t vd = static_cast<int64_t>(d);
    const float value_rms =
        __half2float(__ldg(kv_tok + HC * hidden_size + vd)) * s_inv_v;
    const float signal =
        value_rms * __half2float(__ldg(pre_gamma + vd));
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      half* xp = x_inout + (static_cast<size_t>(tok) * HC + c) * hidden_size + vd;
      const float xv = __half2float(__ldg(xp));
      const float gl =
          s_gate[c] + __half2float(__ldg(per_hc_scales + c * hidden_size + vd));
      *xp = __float2half_rn(fmaf(signal, gl, xv));
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_engram_prepare_rows_fp16(const uint8_t* raw_rows,
                                             const void* head_norms,
                                             const int32_t* token_valid,
                                             void* out_fp16,
                                             int32_t num_tokens,
                                             OnecatStream stream) {
  if (num_tokens < 0) {
    onecat::detail::set_last_error(
        "onecat_engram_prepare_rows_fp16: invalid num_tokens");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (raw_rows == nullptr || head_norms == nullptr || token_valid == nullptr ||
      out_fp16 == nullptr) {
    onecat::detail::set_last_error(
        "onecat_engram_prepare_rows_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "engram_prepare_rows");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total = num_tokens * kEngramHeads;
  const int32_t blocks = total < 65535 ? total : 65535;
  engram_prepare_rows_kernel<<<blocks, 128, 0, cu_stream>>>(
      raw_rows, static_cast<const half*>(head_norms), token_valid,
      static_cast<half*>(out_fp16), num_tokens);
  return check_kernel_launch("engram_prepare_rows_kernel");
}

OnecatStatus onecat_engram_inject_fp16(const OnecatEngramInjectDesc* desc,
                                       OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_engram_inject_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size <= 0 || desc->hc_mult <= 0) {
    onecat::detail::set_last_error(
        "onecat_engram_inject_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->hc_mult != 4) {
    onecat::detail::set_last_error(
        "onecat_engram_inject_fp16: hc_mult must be 4");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->x_inout == nullptr || desc->kv == nullptr ||
      desc->norm_key == nullptr || desc->norm_query == nullptr ||
      desc->pre_gamma == nullptr || desc->per_hc_scales == nullptr ||
      desc->token_valid == nullptr) {
    onecat::detail::set_last_error("onecat_engram_inject_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "engram_inject");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  engram_inject_kernel<<<desc->num_tokens, 256, 0, cu_stream>>>(
      static_cast<half*>(desc->x_inout), static_cast<const half*>(desc->kv),
      static_cast<const half*>(desc->norm_key),
      static_cast<const half*>(desc->norm_query),
      static_cast<const half*>(desc->pre_gamma),
      static_cast<const half*>(desc->per_hc_scales), desc->token_valid,
      desc->num_tokens, desc->hidden_size, desc->norm_eps);
  return check_kernel_launch("engram_inject_kernel");
}

}  // extern "C"
