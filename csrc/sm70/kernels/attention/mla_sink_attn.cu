// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 MLA Sink Attention SM70 Kernel.
// One warp per (token, head); online softmax seeded with the per-head learnable
// sink logit (dropped from the value sum); optional elementwise sigmoid output
// gate; FP32 scores/accumulation, FP16 I/O. Zero local-memory spill.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

constexpr int kMlaNope = 192;
constexpr int kMlaRope = 64;
constexpr int kMlaV = 256;
constexpr int kMlaKvB = kMlaNope + kMlaV;     // 448
constexpr int kMlaQDim = kMlaNope + kMlaRope;  // 256

__device__ __forceinline__ void mla_key_step(
    const half* __restrict__ kv_b, const half* __restrict__ k_pe,
    int32_t slot, int32_t head, int32_t num_heads, float scale,
    const float (&qn)[6], const float (&qp)[2], float& m, float& l,
    float (&acc)[8]) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const half* krow =
      kv_b + (static_cast<size_t>(slot) * num_heads + head) * kMlaKvB;
  float dot = 0.0f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    dot = fmaf(qn[i], __half2float(__ldg(krow + i * 32 + lane)), dot);
  }
  const half* kp = k_pe + static_cast<size_t>(slot) * kMlaRope + lane * 2;
  dot = fmaf(qp[0], __half2float(__ldg(kp)), dot);
  dot = fmaf(qp[1], __half2float(__ldg(kp + 1)), dot);
  const float s = warp_reduce_sum(dot) * scale;

  const half* vp = krow + kMlaNope + lane * 8;
  float v[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) v[r] = __half2float(__ldg(vp + r));

  if (s > m) {
    const float alpha = expf(m - s);
    l = fmaf(l, alpha, 1.0f);
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = fmaf(acc[r], alpha, v[r]);
    m = s;
  } else {
    const float p = expf(s - m);
    l += p;
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = fmaf(p, v[r], acc[r]);
  }
}

__global__ __launch_bounds__(128, 4) void mla_sink_attn_kernel(
    const half* __restrict__ q, const half* __restrict__ kv_b,
    const half* __restrict__ k_pe, const float* __restrict__ sink,
    const half* __restrict__ gate_logits, half* __restrict__ out,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ sel_idx, const int32_t* __restrict__ sel_count,
    int32_t num_tokens, int32_t num_heads, int32_t kv_len, int32_t sel_stride,
    int32_t k_pos_offset, int32_t ring_len, int32_t window, int32_t mask_mode,
    float scale) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (idx >= num_tokens * num_heads) return;
  const int32_t tok = idx / num_heads;
  const int32_t head = idx - tok * num_heads;

  const half* q_row =
      q + (static_cast<size_t>(tok) * num_heads + head) * kMlaQDim;
  float qn[6];
  float qp[2];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    qn[i] = __half2float(__ldg(q_row + i * 32 + lane));
  }
  qp[0] = __half2float(__ldg(q_row + kMlaNope + lane * 2));
  qp[1] = __half2float(__ldg(q_row + kMlaNope + lane * 2 + 1));

  float m = __ldg(sink + head);
  float l = 1.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const int32_t k_end_abs = k_pos_offset + kv_len - 1;
  if (mask_mode == 0) {
    const int32_t qpos = (q_positions != nullptr)
                             ? __ldg(q_positions + tok)
                             : (k_pos_offset + kv_len - num_tokens + tok);
    int32_t p_lo = k_pos_offset;
    int32_t p_hi = qpos < k_end_abs ? qpos : k_end_abs;
    if (window > 0) {
      const int32_t w_lo = qpos - window + 1;
      if (w_lo > p_lo) p_lo = w_lo;
    }
    if (p_lo < 0) p_lo = 0;
    for (int32_t p = p_lo; p <= p_hi; ++p) {
      const int32_t slot =
          (ring_len > 0) ? (p % ring_len) : (p - k_pos_offset);
      mla_key_step(kv_b, k_pe, slot, head, num_heads, scale, qn, qp, m, l, acc);
    }
  } else {
    const int32_t cnt = __ldg(sel_count + tok);
    const int32_t* sel = sel_idx + static_cast<size_t>(tok) * sel_stride;
    const int32_t n = cnt < sel_stride ? cnt : sel_stride;
    for (int32_t j = 0; j < n; ++j) {
      const int32_t p = __ldg(sel + j);
      if (p < k_pos_offset || p > k_end_abs) continue;
      const int32_t slot =
          (ring_len > 0) ? (p % ring_len) : (p - k_pos_offset);
      mla_key_step(kv_b, k_pe, slot, head, num_heads, scale, qn, qp, m, l, acc);
    }
  }

  const float inv_l = 1.0f / l;
  const size_t out_off =
      (static_cast<size_t>(tok) * num_heads + head) * kMlaV + lane * 8;
  half* o_row = out + out_off;
  if (gate_logits != nullptr) {
    const half* g_row = gate_logits + out_off;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float g = sigmoid_f32(__half2float(__ldg(g_row + r)));
      o_row[r] = __float2half_rn(acc[r] * inv_l * g);
    }
  } else {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      o_row[r] = __float2half_rn(acc[r] * inv_l);
    }
  }
}


// ============================================================================
// Fast small-query (q_len <= 8) split-K decode attention.
// One CTA per (head, token) with 16 warps sharing the head's online softmax:
// each warp owns a disjoint strided subset of the allowed keys, loading K/V
// with fully coalesced vector loads (lanes 0..23 hold k_nope dims, lanes
// 24..31 k_pe/gate dims, all 32 lanes hold the 256 V dims). Partial per-warp
// (m, l, acc) states are reduced through shared memory (intra-head split-K);
// the sink logit seeds warp 0 and the optional sigmoid gate is applied in the
// FP32 epilogue. Same semantics as the scalar path: mask_mode 0 (causal +
// optional sliding window) and 2 (explicit selection list), ring wrap,
// k_pos_offset, absolute or compact iota selection lists.
// ============================================================================
constexpr int kDecWarps = 16;
constexpr int kDecThreads = kDecWarps * 32;

__device__ __forceinline__ void decode_unpack8(const uint4& raw,
                                               float (&out)[8]) {
  const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__global__ __launch_bounds__(kDecThreads, 1) void mla_sink_attn_decode_kernel(
    const half* __restrict__ q, const half* __restrict__ kv_b,
    const half* __restrict__ k_pe, const float* __restrict__ sink,
    const half* __restrict__ gate_logits, half* __restrict__ out,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ sel_idx, const int32_t* __restrict__ sel_count,
    int32_t num_tokens, int32_t num_heads, int32_t kv_len, int32_t sel_stride,
    int32_t k_pos_offset, int32_t ring_len, int32_t window, int32_t mask_mode,
    float scale) {
  __shared__ float s_acc[kDecWarps][256];
  __shared__ float s_m[kDecWarps];
  __shared__ float s_l[kDecWarps];

  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t head = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);

  const half* q_row =
      q + (static_cast<size_t>(tok) * num_heads + head) * kMlaQDim;
  float q8[8];
  decode_unpack8(__ldg(reinterpret_cast<const uint4*>(q_row + lane * 8)), q8);

  const int32_t k_end_abs = k_pos_offset + kv_len - 1;
  const float sink_v = __ldg(sink + head);
  float m = (warp == 0) ? sink_v : -INFINITY;
  float l = (warp == 0) ? 1.0f : 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  auto step = [&](int32_t slot) {
    const half* krow =
        kv_b + (static_cast<size_t>(slot) * num_heads + head) * kMlaKvB;
    uint4 kraw;
    if (lane < 24) {
      kraw = __ldg(reinterpret_cast<const uint4*>(krow + lane * 8));
    } else {
      kraw = __ldg(reinterpret_cast<const uint4*>(
          k_pe + static_cast<size_t>(slot) * kMlaRope + (lane - 24) * 8));
    }
    const uint4 vraw =
        __ldg(reinterpret_cast<const uint4*>(krow + kMlaNope + lane * 8));
    float k8[8];
    float v8[8];
    decode_unpack8(kraw, k8);
    decode_unpack8(vraw, v8);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(q8[i], k8[i], dot);
    const float s = warp_reduce_sum(dot) * scale;
    if (s > m) {
      const float alpha = expf(m - s);
      l = fmaf(l, alpha, 1.0f);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, v8[i]);
      m = s;
    } else {
      const float p = expf(s - m);
      l += p;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, v8[i], acc[i]);
    }
  };

  if (mask_mode == 0) {
    const int32_t qpos = (q_positions != nullptr)
                             ? __ldg(q_positions + tok)
                             : (k_pos_offset + kv_len - num_tokens + tok);
    int32_t p_lo = k_pos_offset;
    const int32_t p_hi = qpos < k_end_abs ? qpos : k_end_abs;
    if (window > 0) {
      const int32_t w_lo = qpos - window + 1;
      if (w_lo > p_lo) p_lo = w_lo;
    }
    if (p_lo < 0) p_lo = 0;
    for (int32_t p = p_lo + warp; p <= p_hi; p += kDecWarps) {
      const int32_t slot =
          (ring_len > 0) ? (p % ring_len) : (p - k_pos_offset);
      step(slot);
    }
  } else {
    const int32_t cnt = __ldg(sel_count + tok);
    const int32_t* sel = sel_idx + static_cast<size_t>(tok) * sel_stride;
    const int32_t n = cnt < sel_stride ? cnt : sel_stride;
    for (int32_t j = warp; j < n; j += kDecWarps) {
      const int32_t p = __ldg(sel + j);
      if (p < k_pos_offset || p > k_end_abs) continue;
      const int32_t slot =
          (ring_len > 0) ? (p % ring_len) : (p - k_pos_offset);
      step(slot);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
  if (lane == 0) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
  __syncthreads();

  if (warp != 0) return;

  float M = -INFINITY;
#pragma unroll
  for (int w = 0; w < kDecWarps; ++w) M = fmaxf(M, s_m[w]);
  float L = 0.0f;
  float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int w = 0; w < kDecWarps; ++w) {
    const float wg = expf(s_m[w] - M);
    L = fmaf(s_l[w], wg, L);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o8[i] = fmaf(wg, s_acc[w][lane * 8 + i], o8[i]);
  }
  const float inv_l = 1.0f / L;
  const size_t out_off =
      (static_cast<size_t>(tok) * num_heads + head) * kMlaV + lane * 8;
  if (gate_logits != nullptr) {
    float g8[8];
    decode_unpack8(
        __ldg(reinterpret_cast<const uint4*>(gate_logits + out_off)), g8);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o8[i] *= sigmoid_f32(g8[i]) * inv_l;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= inv_l;
  }
  uint4 packed;
  half* oh = reinterpret_cast<half*>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2half_rn(o8[i]);
  *reinterpret_cast<uint4*>(out + out_off) = packed;
}

}  // namespace

extern "C" {

OnecatStatus onecat_mla_sink_attn_fp16(const OnecatMlaSinkAttnDesc* desc,
                                       OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_mla_sink_attn_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_heads <= 0 || desc->kv_len < 0 ||
      desc->sel_stride < 0 || desc->window < 0 ||
      desc->qk_nope_dim != kMlaNope || desc->qk_rope_dim != kMlaRope ||
      desc->v_head_dim != kMlaV ||
      (desc->mask_mode != 0 && desc->mask_mode != 2) ||
      !(desc->scale > 0.0f)) {
    onecat::detail::set_last_error(
        "onecat_mla_sink_attn_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->q == nullptr || desc->out == nullptr || desc->sink == nullptr ||
      (desc->kv_len > 0 && (desc->kv_b == nullptr || desc->k_pe == nullptr)) ||
      (desc->mask_mode == 2 &&
       (desc->sel_idx == nullptr || desc->sel_count == nullptr ||
        desc->sel_stride <= 0))) {
    onecat::detail::set_last_error("onecat_mla_sink_attn_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "mla_sink_attn");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens >= 1 && desc->num_tokens <= 8) {
    // Small-query (decode / verify) split-K fast path: one CTA per (head, token).
    const dim3 grid(static_cast<unsigned>(desc->num_heads),
                    static_cast<unsigned>(desc->num_tokens), 1u);
    mla_sink_attn_decode_kernel<<<grid, kDecThreads, 0, cu_stream>>>(
        static_cast<const half*>(desc->q),
        static_cast<const half*>(desc->kv_b),
        static_cast<const half*>(desc->k_pe), desc->sink,
        static_cast<const half*>(desc->gate_logits),
        static_cast<half*>(desc->out), desc->q_positions, desc->sel_idx,
        desc->sel_count, desc->num_tokens, desc->num_heads, desc->kv_len,
        desc->sel_stride, desc->k_pos_offset, desc->ring_len, desc->window,
        desc->mask_mode, desc->scale);
    return check_kernel_launch("mla_sink_attn_decode_kernel");
  }
  const int32_t blocks = ceil_div(desc->num_tokens * desc->num_heads, 4);
  mla_sink_attn_kernel<<<blocks, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->q), static_cast<const half*>(desc->kv_b),
      static_cast<const half*>(desc->k_pe), desc->sink,
      static_cast<const half*>(desc->gate_logits),
      static_cast<half*>(desc->out), desc->q_positions, desc->sel_idx,
      desc->sel_count, desc->num_tokens, desc->num_heads, desc->kv_len,
      desc->sel_stride, desc->k_pos_offset, desc->ring_len, desc->window,
      desc->mask_mode, desc->scale);
  return check_kernel_launch("mla_sink_attn_kernel");
}

}  // extern "C"
