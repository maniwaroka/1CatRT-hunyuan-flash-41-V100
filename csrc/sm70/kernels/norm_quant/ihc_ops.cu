// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 iHC (Multi-Stream Hyper-Connection) SM70 Kernels.
//   - onecat_ihc_pre_fp16   flat RMSNorm -> [2*HC] mixes -> pre/post gates -> cur
//   - onecat_ihc_post_fp16  x_new[t,h,:] = x[t,h,:] + y[t,:] * post[t,h]
//   - onecat_ihc_head_fp16  [HC] mixes -> collapse HC streams to one hidden row
// All arithmetic is FP32; inputs/outputs are FP16. Zero local-memory spill.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;

constexpr int kIhcThreads = 256;
constexpr int kIhcWarps = kIhcThreads / 32;

// Flat RMSNorm over the HC*hidden row and the 2*HC hc_fn rows, one CTA per
// token. Each thread accumulates its slice of x^2 and of the 2*HC dot products,
// then the block reduces them in a single shared-memory pass.
template <int HC>
__global__ __launch_bounds__(kIhcThreads, 2) void ihc_pre_kernel(
    const half* __restrict__ x, const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base, const float* __restrict__ hc_scale,
    half* __restrict__ cur, float* __restrict__ post, int32_t num_tokens,
    int32_t hidden_size, float norm_eps, float hc_eps, float hc_magnitude) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t flat = HC * hidden_size;
  const half* x_row = x + static_cast<size_t>(tok) * flat;

  __shared__ float s_warp[kIhcWarps][2 * HC + 1];
  __shared__ float s_tot[2 * HC + 1];
  __shared__ float s_pre[HC];

  float dots[2 * HC];
#pragma unroll
  for (int j = 0; j < 2 * HC; ++j) dots[j] = 0.0f;
  float ss = 0.0f;
  for (int32_t k = tid; k < flat; k += kIhcThreads) {
    const float xv = __half2float(__ldg(x_row + k));
    ss = fmaf(xv, xv, ss);
#pragma unroll
    for (int j = 0; j < 2 * HC; ++j) {
      dots[j] = fmaf(xv, __ldg(hc_fn + static_cast<size_t>(j) * flat + k),
                     dots[j]);
    }
  }
  ss = onecat::sm70::warp_reduce_sum(ss);
#pragma unroll
  for (int j = 0; j < 2 * HC; ++j) {
    dots[j] = onecat::sm70::warp_reduce_sum(dots[j]);
  }
  if (lane == 0) {
    s_warp[warp][0] = ss;
#pragma unroll
    for (int j = 0; j < 2 * HC; ++j) s_warp[warp][1 + j] = dots[j];
  }
  __syncthreads();
  if (tid < 2 * HC + 1) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kIhcWarps; ++w) total += s_warp[w][tid];
    s_tot[tid] = total;
  }
  __syncthreads();

  const float inv_rms =
      rsqrtf(s_tot[0] / static_cast<float>(flat) + norm_eps);
  if (tid < HC) {
    const float m_pre = s_tot[1 + tid] * inv_rms;
    const float m_post = s_tot[1 + HC + tid] * inv_rms;
    s_pre[tid] = sigmoid_f32(fmaf(m_pre, hc_scale[0], hc_base[tid])) + hc_eps;
    post[static_cast<size_t>(tok) * HC + tid] =
        fmaf(sigmoid_f32(fmaf(m_post, hc_scale[1], hc_base[HC + tid])),
             hc_magnitude, hc_eps);
  }
  __syncthreads();

  half* cur_row = cur + static_cast<size_t>(tok) * hidden_size;
  for (int32_t d = tid; d < hidden_size; d += kIhcThreads) {
    float acc = 0.0f;
#pragma unroll
    for (int h = 0; h < HC; ++h) {
      acc = fmaf(__half2float(__ldg(x_row + static_cast<size_t>(h) * hidden_size + d)),
                 s_pre[h], acc);
    }
    cur_row[d] = __float2half_rn(acc);
  }
}

// One CTA per token: flat RMSNorm, then sigmoid(mixes * scale + base) + eps and
// collapse the HC streams into a single hidden row.
template <int HC>
__global__ __launch_bounds__(kIhcThreads, 2) void ihc_head_kernel(
    const half* __restrict__ x, const float* __restrict__ hc_fn,
    const float* __restrict__ hc_base, const float* __restrict__ hc_scale,
    half* __restrict__ out, int32_t num_tokens, int32_t hidden_size,
    float norm_eps, float hc_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t flat = HC * hidden_size;
  const half* x_row = x + static_cast<size_t>(tok) * flat;

  __shared__ float s_warp[kIhcWarps][HC + 1];
  __shared__ float s_tot[HC + 1];
  __shared__ float s_pre[HC];

  float dots[HC];
#pragma unroll
  for (int j = 0; j < HC; ++j) dots[j] = 0.0f;
  float ss = 0.0f;
  for (int32_t k = tid; k < flat; k += kIhcThreads) {
    const float xv = __half2float(__ldg(x_row + k));
    ss = fmaf(xv, xv, ss);
#pragma unroll
    for (int j = 0; j < HC; ++j) {
      dots[j] = fmaf(xv, __ldg(hc_fn + static_cast<size_t>(j) * flat + k),
                     dots[j]);
    }
  }
  ss = onecat::sm70::warp_reduce_sum(ss);
#pragma unroll
  for (int j = 0; j < HC; ++j) {
    dots[j] = onecat::sm70::warp_reduce_sum(dots[j]);
  }
  if (lane == 0) {
    s_warp[warp][0] = ss;
#pragma unroll
    for (int j = 0; j < HC; ++j) s_warp[warp][1 + j] = dots[j];
  }
  __syncthreads();
  if (tid < HC + 1) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kIhcWarps; ++w) total += s_warp[w][tid];
    s_tot[tid] = total;
  }
  __syncthreads();

  const float inv_rms =
      rsqrtf(s_tot[0] / static_cast<float>(flat) + norm_eps);
  if (tid < HC) {
    const float mix = s_tot[1 + tid] * inv_rms;
    s_pre[tid] = sigmoid_f32(fmaf(mix, hc_scale[0], hc_base[tid])) + hc_eps;
  }
  __syncthreads();

  half* out_row = out + static_cast<size_t>(tok) * hidden_size;
  for (int32_t d = tid; d < hidden_size; d += kIhcThreads) {
    float acc = 0.0f;
#pragma unroll
    for (int h = 0; h < HC; ++h) {
      acc = fmaf(__half2float(__ldg(x_row + static_cast<size_t>(h) * hidden_size + d)),
                 s_pre[h], acc);
    }
    out_row[d] = __float2half_rn(acc);
  }
}

template <int HC>
__global__ __launch_bounds__(256, 4) void ihc_post_kernel(
    const half* __restrict__ x, const half* __restrict__ y,
    const float* __restrict__ post, half* __restrict__ x_out,
    int32_t num_rows, int32_t hidden_size) {
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t row = static_cast<int32_t>(blockIdx.x); row < num_rows;
       row += stride) {
    const int32_t tok = row / HC;
    const int32_t h = row - tok * HC;
    const float p = __ldg(post + row);
    const half* x_row = x + static_cast<size_t>(row) * hidden_size;
    const half* y_row = y + static_cast<size_t>(tok) * hidden_size;
    half* o_row = x_out + static_cast<size_t>(row) * hidden_size;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size;
         d += 256) {
      const float xv = __half2float(__ldg(x_row + d));
      const float yv = __half2float(__ldg(y_row + d));
      o_row[d] = __float2half_rn(fmaf(yv, p, xv));
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_ihc_pre_fp16(const OnecatIhcPreDesc* desc,
                                 OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size <= 0 || desc->hc_mult <= 0) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->hc_mult != 4) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: hc_mult must be 4");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->x == nullptr || desc->hc_fn == nullptr || desc->hc_base == nullptr ||
      desc->hc_scale == nullptr || desc->cur == nullptr ||
      desc->post == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "ihc_pre");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ihc_pre_kernel<4><<<desc->num_tokens, kIhcThreads, 0, cu_stream>>>(
      static_cast<const half*>(desc->x), desc->hc_fn, desc->hc_base,
      desc->hc_scale, static_cast<half*>(desc->cur), desc->post,
      desc->num_tokens, desc->hidden_size, desc->norm_eps, desc->hc_eps,
      desc->hc_magnitude);
  return check_kernel_launch("ihc_pre_kernel");
}

OnecatStatus onecat_ihc_post_fp16(const OnecatIhcPostDesc* desc,
                                  OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_post_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size <= 0 || desc->hc_mult <= 0) {
    onecat::detail::set_last_error("onecat_ihc_post_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->hc_mult != 4) {
    onecat::detail::set_last_error("onecat_ihc_post_fp16: hc_mult must be 4");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->x == nullptr || desc->y == nullptr || desc->post == nullptr ||
      desc->x_out == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_post_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "ihc_post");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t num_rows = desc->num_tokens * 4;
  const int32_t blocks =
      num_rows < 65535 ? num_rows : 65535;
  ihc_post_kernel<4><<<blocks, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->x), static_cast<const half*>(desc->y),
      desc->post, static_cast<half*>(desc->x_out), num_rows,
      desc->hidden_size);
  return check_kernel_launch("ihc_post_kernel");
}

OnecatStatus onecat_ihc_head_fp16(const OnecatIhcHeadDesc* desc,
                                  OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_head_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size <= 0 || desc->hc_mult <= 0) {
    onecat::detail::set_last_error("onecat_ihc_head_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->hc_mult != 4) {
    onecat::detail::set_last_error("onecat_ihc_head_fp16: hc_mult must be 4");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->x == nullptr || desc->hc_fn == nullptr || desc->hc_base == nullptr ||
      desc->hc_scale == nullptr || desc->out == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_head_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "ihc_head");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ihc_head_kernel<4><<<desc->num_tokens, kIhcThreads, 0, cu_stream>>>(
      static_cast<const half*>(desc->x), desc->hc_fn, desc->hc_base,
      desc->hc_scale, static_cast<half*>(desc->out), desc->num_tokens,
      desc->hidden_size, desc->norm_eps, desc->hc_eps);
  return check_kernel_launch("ihc_head_kernel");
}

}  // extern "C"
