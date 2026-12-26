// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash vision tower kernels (generic CUDA, portable to SM70/SM86).
//   1. onecat_hy41_vision_merge_fp16                 2x2 RMSNorm-merge matrix in Conv2d (c, dy, dx) order
//   2. onecat_hy41_vision_rowmap_newline_fp16        proj2 cells -> [rows, cols+1, hidden] + learned newline
//   3. onecat_hy41_rope_tail64_mrope_fp16            interleaved 3D MRoPE tail-64 rotation ([12, 10, 10])
//   4. onecat_hy41_indexer_pool_mrope_fix_fp16       rotate pooled indexer keys from scalar 4g to 3D MRoPE
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;

// Interleaved MRoPE pair-to-axis map for mrope_section [12, 10, 10] (32 rotary pairs).
// H takes pairs 1,4,...,28; W takes 2,5,...,29; everything else is T.
__device__ __forceinline__ int hy41_mrope_axis(int32_t pair) {
  if (pair < 30) {
    if ((pair % 3) == 1) return 1;
    if ((pair % 3) == 2) return 2;
  }
  return 0;
}

// 1. Merge normalized patch vectors into the 2x2 Conv2d column order.
//    normed: fp16 [grid_h * grid_w, hidden] (already RMSNorm'ed with perceive.norm)
//    out:    fp16 [oh * ow, hidden * 4], out[cell, c*4 + (dy*2+dx)]
__global__ __launch_bounds__(256, 4) void hy41_vision_merge_kernel(
    const half* __restrict__ normed, half* __restrict__ out, int32_t grid_h,
    int32_t grid_w, int32_t hidden) {
  const int32_t oh = grid_h >> 1;
  const int32_t ow = grid_w >> 1;
  const int32_t cell = static_cast<int32_t>(blockIdx.x);
  if (cell >= oh * ow) return;
  const int32_t oy = cell / ow;
  const int32_t ox = cell - oy * ow;
  const int32_t base = (oy * 2) * grid_w + ox * 2;
  const half* p00 = normed + static_cast<size_t>(base) * hidden;
  const half* p01 = p00 + hidden;
  const half* p10 = p00 + static_cast<size_t>(grid_w) * hidden;
  const half* p11 = p10 + hidden;
  half* dst = out + static_cast<size_t>(cell) * hidden * 4;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < hidden;
       c += static_cast<int32_t>(blockDim.x)) {
    const half2 lo = __halves2half2(__ldg(p00 + c), __ldg(p01 + c));
    const half2 hi = __halves2half2(__ldg(p10 + c), __ldg(p11 + c));
    *reinterpret_cast<half2*>(dst + static_cast<size_t>(c) * 4) = lo;
    *reinterpret_cast<half2*>(dst + static_cast<size_t>(c) * 4 + 2) = hi;
  }
}

// 2. Map proj2 FP32 cells [oh*ow, hidden] to FP16 rows [oh, ow+1, hidden] with the
//    learned image_newline at column ow of every row.
__global__ __launch_bounds__(256, 4) void hy41_vision_rowmap_newline_kernel(
    const float* __restrict__ cells, const half* __restrict__ newline,
    half* __restrict__ rows, int32_t oh, int32_t ow, int32_t hidden) {
  const int32_t out_row = static_cast<int32_t>(blockIdx.x);
  const int32_t stride = ow + 1;
  if (out_row >= oh * stride) return;
  const int32_t r = out_row / stride;
  const int32_t c = out_row - r * stride;
  half* dst = rows + static_cast<size_t>(out_row) * hidden;
  if (c == ow) {
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden;
         d += static_cast<int32_t>(blockDim.x)) {
      dst[d] = __ldg(newline + d);
    }
  } else {
    const float* src =
        cells + static_cast<size_t>(r * ow + c) * hidden;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden;
         d += static_cast<int32_t>(blockDim.x)) {
      dst[d] = __float2half_rn(__ldg(src + d));
    }
  }
}

// 3. Interleaved 3D MRoPE tail-64 rotation. `mrope_table` is [3, stride] i32:
//    axis 0 (T) at table[0*stride + tok], H at [1*stride + tok], W at [2*stride + tok].
__global__ __launch_bounds__(128, 4) void hy41_rope_tail64_mrope_kernel(
    half* __restrict__ x_inout, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ mrope_table, int32_t stride, int32_t num_tokens,
    int32_t num_heads, int32_t head_dim, int32_t max_position) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t th = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t total = num_tokens * num_heads;
  if (th >= total) return;
  const int32_t tok = th / num_heads;
  const int32_t axis = hy41_mrope_axis(lane);
  int32_t p = __ldg(mrope_table + static_cast<size_t>(axis) * stride + tok);
  if (p < 0) {
    p = 0;
  } else if (p >= max_position) {
    p = max_position - 1;
  }
  const float* cs = cos_sin_cache + static_cast<size_t>(p) * 64;
  const float c = __ldg(cs + lane);
  const float s = __ldg(cs + 32 + lane);
  half* ptr = x_inout + static_cast<size_t>(th) * head_dim +
              (head_dim - 64) + lane * 2;
  const float a = __half2float(ptr[0]);
  const float b = __half2float(ptr[1]);
  ptr[0] = __float2half_rn(a * c - b * s);
  ptr[1] = __float2half_rn(a * s + b * c);
}

// 4. Rotate newly pooled indexer keys (already roped at scalar position 4*g) to the
//    3D MRoPE position of token 4*g. Pairs use mrope_axis; positions at or beyond
//    `table_len` are isotropic `idx + delta` (decode after the prompt).
__global__ __launch_bounds__(32, 8) void hy41_indexer_pool_mrope_fix_kernel(
    half* __restrict__ pooled, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ mrope_table, int32_t stride, int32_t table_len,
    int32_t delta, int32_t max_position, int32_t group_start,
    int32_t num_groups) {
  const int32_t gi = static_cast<int32_t>(blockIdx.x);
  if (gi >= num_groups) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t g = group_start + gi;
  const int32_t idx = g * 4;
  const int32_t axis = hy41_mrope_axis(lane);
  int32_t pn = (idx < table_len)
                   ? __ldg(mrope_table + static_cast<size_t>(axis) * stride + idx)
                   : idx + delta;
  if (pn == idx) return;
  int32_t ci = idx;
  if (ci < 0) ci = 0;
  else if (ci >= max_position) ci = max_position - 1;
  if (pn < 0) pn = 0;
  else if (pn >= max_position) pn = max_position - 1;
  const float* cs_i = cos_sin_cache + static_cast<size_t>(ci) * 64;
  const float* cs_p = cos_sin_cache + static_cast<size_t>(pn) * 64;
  const float c_i = __ldg(cs_i + lane);
  const float s_i = __ldg(cs_i + 32 + lane);
  const float c_p = __ldg(cs_p + lane);
  const float s_p = __ldg(cs_p + 32 + lane);
  // R(pn - idx) = R(pn) * R(-idx)
  const float cd = c_p * c_i + s_p * s_i;
  const float sd = s_p * c_i - c_p * s_i;
  half* ptr = pooled + static_cast<size_t>(gi) * 128 + 64 + lane * 2;
  const float x0 = __half2float(ptr[0]);
  const float x1 = __half2float(ptr[1]);
  ptr[0] = __float2half_rn(x0 * cd - x1 * sd);
  ptr[1] = __float2half_rn(x0 * sd + x1 * cd);
}

}  // namespace

extern "C" {

OnecatStatus onecat_hy41_vision_merge_fp16(const void* normed, void* out,
                                           int32_t grid_h, int32_t grid_w,
                                           int32_t hidden,
                                           OnecatStream stream) {
  if (normed == nullptr || out == nullptr || grid_h <= 0 || grid_w <= 0 ||
      (grid_h & 1) != 0 || (grid_w & 1) != 0 || hidden <= 0) {
    onecat::detail::set_last_error("hy41_vision_merge: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hy41_vision_merge");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int32_t cells = (grid_h >> 1) * (grid_w >> 1);
  hy41_vision_merge_kernel<<<cells, 256, 0, cu>>>(
      static_cast<const half*>(normed), static_cast<half*>(out), grid_h,
      grid_w, hidden);
  return check_kernel_launch("hy41_vision_merge_kernel");
}

OnecatStatus onecat_hy41_vision_rowmap_newline_fp16(
    const float* cells, const void* newline, void* rows, int32_t oh, int32_t ow,
    int32_t hidden, OnecatStream stream) {
  if (cells == nullptr || newline == nullptr || rows == nullptr || oh <= 0 ||
      ow <= 0 || hidden <= 0) {
    onecat::detail::set_last_error("hy41_vision_rowmap_newline: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "hy41_vision_rowmap_newline");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int32_t out_rows = oh * (ow + 1);
  hy41_vision_rowmap_newline_kernel<<<out_rows, 256, 0, cu>>>(
      cells, static_cast<const half*>(newline), static_cast<half*>(rows), oh,
      ow, hidden);
  return check_kernel_launch("hy41_vision_rowmap_newline_kernel");
}

OnecatStatus onecat_hy41_rope_tail64_mrope_fp16(
    void* x_inout, const float* cos_sin_cache, const int32_t* mrope_table,
    int32_t stride, int32_t num_tokens, int32_t num_heads, int32_t head_dim,
    int32_t max_position, OnecatStream stream) {
  if (x_inout == nullptr || cos_sin_cache == nullptr ||
      mrope_table == nullptr || stride < num_tokens || num_tokens <= 0 ||
      num_heads <= 0 || head_dim < 64 || head_dim > 256 ||
      (head_dim & 1) != 0 || max_position <= 0) {
    onecat::detail::set_last_error("hy41_rope_tail64_mrope: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hy41_rope_tail64_mrope");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int32_t total = num_tokens * num_heads;
  const int32_t blocks = (total + 3) / 4;
  hy41_rope_tail64_mrope_kernel<<<blocks, 128, 0, cu>>>(
      static_cast<half*>(x_inout), cos_sin_cache, mrope_table, stride,
      num_tokens, num_heads, head_dim, max_position);
  return check_kernel_launch("hy41_rope_tail64_mrope_kernel");
}

OnecatStatus onecat_hy41_indexer_pool_mrope_fix_fp16(
    void* pooled, const float* cos_sin_cache, const int32_t* mrope_table,
    int32_t stride, int32_t table_len, int32_t delta, int32_t max_position,
    int32_t group_start, int32_t num_groups, OnecatStream stream) {
  if (pooled == nullptr || cos_sin_cache == nullptr ||
      mrope_table == nullptr || stride < 0 || table_len < 0 ||
      max_position <= 0 || group_start < 0 || num_groups < 0) {
    onecat::detail::set_last_error("hy41_indexer_pool_mrope_fix: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_groups == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "hy41_indexer_pool_mrope_fix");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  hy41_indexer_pool_mrope_fix_kernel<<<num_groups, 32, 0, cu>>>(
      static_cast<half*>(pooled), cos_sin_cache, mrope_table, stride, table_len,
      delta, max_position, group_start, num_groups);
  return check_kernel_launch("hy41_indexer_pool_mrope_fix_kernel");
}

}  // extern "C"
