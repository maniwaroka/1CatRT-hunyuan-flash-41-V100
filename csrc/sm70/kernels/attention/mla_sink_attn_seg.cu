// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Segmented DSA prefill attention entry point + online-softmax
// segment combine kernels for long max_context prefill:
//   - onecat_hy41_mla_sink_attn_prefill_seg_fp16: builds the absolute selection
//     bitset (mask_mode 2) and launches the segmented fast prefill kernel over
//     one key segment [k_pos_offset, k_pos_offset + kv_len); writes normalized
//     ungated FP16 segment output + raw per-(row,head) [m,l] F32 state.
//   - onecat_hy41_attn_seg_accumulate_fp32: combine normalized segment outputs
//     into an unnormalized FP32 online-softmax accumulator (reset = first).
//   - onecat_hy41_attn_seg_finalize_fp16: normalize accumulator + optional
//     sigmoid(gate) epilogue -> FP16 output.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;

constexpr int32_t kSegDim = 256;
constexpr int32_t kAccumWarps = 8;
constexpr int32_t kAccumThreads = kAccumWarps * 32;

// Same absolute selection-bitset build as mla_sink_attn_prefill.cu: row r of
// workspace holds bits for absolute positions p <= k_end selected by
// sel_idx[r, 0..sel_count[r]).
__global__ __launch_bounds__(256, 4) void seg_sel_bitset_build_kernel(
    const int32_t* __restrict__ sel_idx, const int32_t* __restrict__ sel_count,
    uint64_t* __restrict__ bits, int32_t num_queries, int32_t sel_stride,
    int32_t words, int32_t k_end) {
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 256 +
                      static_cast<int32_t>(threadIdx.x);
  if (row >= num_queries) return;
  uint64_t* rowbits = bits + static_cast<size_t>(row) * words;
  for (int32_t w = 0; w < words; ++w) rowbits[w] = 0ULL;
  int32_t cnt = __ldg(sel_count + row);
  if (cnt <= 0) return;
  if (cnt > sel_stride) cnt = sel_stride;
  const int32_t* sel = sel_idx + static_cast<size_t>(row) * sel_stride;
  for (int32_t i = 0; i < cnt; ++i) {
    const int32_t p = __ldg(sel + i);
    if (p < 0 || p > k_end) continue;
    rowbits[p >> 6] |= (1ULL << (p & 63));
  }
}

// One warp per (row, head); every lane handles a strided slice of dim (256).
// Online-softmax combine:
//   reset != 0: acc_o = seg_o * seg_l, acc_ml = seg_ml
//   reset == 0: no-op when seg is empty/invalid; else
//     m_new = max(am, sm); a = exp(am-m_new); b = exp(sm-m_new);
//     acc_l = al*a + sl*b; acc_o = ao*a + seg_o*sl*b.
__global__ __launch_bounds__(kAccumThreads) void attn_seg_accumulate_kernel(
    float* __restrict__ acc_o, float* __restrict__ acc_ml,
    const float* __restrict__ seg_o, const float* __restrict__ seg_ml,
    int32_t rows, int32_t heads, int32_t dim, int32_t reset) {
  const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t pair = static_cast<int64_t>(blockIdx.x) * kAccumWarps +
                       warp_in_block;
  const int64_t npairs = static_cast<int64_t>(rows) * heads;
  if (pair >= npairs) return;
  const int64_t mi = pair * 2;
  const int64_t base = pair * dim;

  const float sm = __ldg(seg_ml + mi);
  const float sl = __ldg(seg_ml + mi + 1);
  const bool seg_ok = isfinite(sm) && isfinite(sl) && sl > 0.0f;

  if (reset != 0) {
    const float keep = seg_ok ? sl : 0.0f;
    if (lane == 0) {
      acc_ml[mi] = isfinite(sm) ? sm : -1e30f;
      acc_ml[mi + 1] = keep;
    }
    for (int32_t d = lane; d < dim; d += 32) {
      const int64_t idx = base + d;
      const float o = seg_ok ? __ldg(seg_o + idx) : 0.0f;
      acc_o[idx] = o * keep;
    }
    return;
  }

  if (!seg_ok) return;

  const float am = __ldg(acc_ml + mi);
  const float al = __ldg(acc_ml + mi + 1);
  const bool acc_ok = isfinite(am) && isfinite(al);
  const float m_new = acc_ok ? fmaxf(am, sm) : sm;
  const float a = acc_ok ? expf(am - m_new) : 0.0f;
  const float b = expf(sm - m_new);
  const float al_new = (acc_ok ? al * a : 0.0f) + sl * b;
  if (lane == 0) {
    acc_ml[mi] = m_new;
    acc_ml[mi + 1] = al_new;
  }
  for (int32_t d = lane; d < dim; d += 32) {
    const int64_t idx = base + d;
    const float so = __ldg(seg_o + idx);
    const float ao = acc_ok ? acc_o[idx] : 0.0f;
    acc_o[idx] = ao * a + so * (sl * b);
  }
}

// One CTA per (row, head): out = (acc_o / acc_l) * sigmoid(gate).
__global__ __launch_bounds__(256) void attn_seg_finalize_kernel(
    const float* __restrict__ acc_o, const float* __restrict__ acc_ml,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
    int32_t rows, int32_t heads, int32_t dim) {
  const int64_t pair = static_cast<int64_t>(blockIdx.x);
  const int64_t npairs = static_cast<int64_t>(rows) * heads;
  if (pair >= npairs) return;
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (d >= dim) return;
  const int64_t idx = pair * dim + d;
  const float l = __ldg(acc_ml + pair * 2 + 1);
  const float inv = (isfinite(l) && l > 0.0f) ? (1.0f / l) : 0.0f;
  float o = __ldg(acc_o + idx) * inv;
  if (gate != nullptr) {
    const float g = __half2float(
        __ldg(reinterpret_cast<const __half*>(gate) + idx));
    o *= sigmoid_f32(g);
  }
  reinterpret_cast<__half*>(out)[idx] = __float2half_rn(o);
}

}  // namespace

// Defined in mla_sink_attn_prefill_fast.cu (anonymous namespace internals are
// file-local; only this launcher has external linkage).
bool hy41_mla_sink_attn_prefill_seg_fast_launch(
    const OnecatHy41MlaPrefillSegDesc* desc, const uint64_t* sel_bits,
    int32_t bits_words, cudaStream_t cu_stream, int dev);

// Defined in mla_sink_attn_prefill.cu: scalar prefill kernel in segmented mode
// for short query chunks (num_tokens < 96).
bool hy41_mla_sink_attn_prefill_seg_scalar_launch(
    const OnecatHy41MlaPrefillSegDesc* desc, const uint64_t* sel_bits,
    int32_t bits_words, cudaStream_t cu_stream, int dev);

extern "C" {

OnecatStatus onecat_hy41_mla_sink_attn_prefill_seg_fp16(
    const OnecatHy41MlaPrefillSegDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_seg_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_heads <= 0 || desc->kv_len < 0 ||
      desc->sel_stride < 0 || desc->window < 0 || desc->ring_len != 0 ||
      desc->qk_nope_dim != 192 || desc->qk_rope_dim != 64 ||
      desc->v_head_dim != 256 || desc->k_pos_offset < 0 ||
      (desc->mask_mode != 0 && desc->mask_mode != 2) ||
      !(desc->scale > 0.0f)) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_seg_fp16: invalid arguments "
        "(ring_len must be 0, k_pos_offset >= 0, dims 192/64/256)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->q == nullptr || desc->out == nullptr || desc->sink == nullptr ||
      desc->seg_ml == nullptr || desc->q_positions == nullptr ||
      (desc->kv_len > 0 &&
       (desc->kv_b == nullptr || desc->k_pe == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_seg_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t k_end64 =
      static_cast<int64_t>(desc->k_pos_offset) + desc->kv_len - 1;
  int32_t words = 1;
  if (k_end64 >= 0) {
    words = static_cast<int32_t>((k_end64 + 64) / 64);
  }
  if (desc->mask_mode == 2 && desc->kv_len > 0) {
    if (desc->sel_idx == nullptr || desc->sel_count == nullptr ||
        desc->sel_stride <= 0 || desc->workspace == nullptr) {
      onecat::detail::set_last_error(
          "onecat_hy41_mla_sink_attn_prefill_seg_fp16: mask_mode 2 needs "
          "sel_idx/sel_count/workspace");
      return ONECAT_ERR_INVALID_ARG;
    }
    const uint64_t need = static_cast<uint64_t>(desc->num_tokens) *
                          static_cast<uint64_t>(words) * 8u;
    if (desc->workspace_bytes < need) {
      onecat::detail::set_last_error(
          "onecat_hy41_mla_sink_attn_prefill_seg_fp16: workspace too small");
      return ONECAT_ERR_OOM;
    }
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "mla_prefill_seg");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->mask_mode == 2 && desc->kv_len > 0) {
    const int32_t blocks = (desc->num_tokens + 255) / 256;
    seg_sel_bitset_build_kernel<<<blocks, 256, 0, cu_stream>>>(
        desc->sel_idx, desc->sel_count,
        static_cast<uint64_t*>(desc->workspace), desc->num_tokens,
        desc->sel_stride, words, static_cast<int32_t>(k_end64));
    OnecatStatus bst = check_kernel_launch("seg_sel_bitset_build_kernel");
    if (bst != ONECAT_OK) return bst;
  }
  const uint64_t* sel_bits =
      (desc->mask_mode == 2 && desc->kv_len > 0)
          ? reinterpret_cast<const uint64_t*>(desc->workspace)
          : nullptr;
  if (desc->num_tokens >= 96) {
    if (!hy41_mla_sink_attn_prefill_seg_fast_launch(desc, sel_bits, words,
                                                    cu_stream, dev)) {
      onecat::detail::set_last_error(
          "onecat_hy41_mla_sink_attn_prefill_seg_fp16: segmented fast kernel "
          "launch setup failed (smem attribute)");
      return ONECAT_ERR_CUDA;
    }
    return check_kernel_launch("mla_sink_prefill_flash_v100_fast_seg_kernel");
  }
  // Short remainder chunks (1 <= num_tokens < 96) use the scalar WMMA prefill
  // kernel with the same sink-injection/ungated/seg_ml contract.
  if (!hy41_mla_sink_attn_prefill_seg_scalar_launch(desc, sel_bits, words,
                                                    cu_stream, dev)) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_seg_fp16: segmented scalar kernel "
        "launch setup failed (smem attribute)");
    return ONECAT_ERR_CUDA;
  }
  return check_kernel_launch("mla_sink_prefill_flash_v100_seg_kernel");
}

OnecatStatus onecat_hy41_attn_seg_accumulate_fp32(
    const OnecatHy41AttnSegAccumDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_attn_seg_accumulate_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rows < 0 || desc->heads <= 0 || desc->dim != kSegDim) {
    onecat::detail::set_last_error(
        "onecat_hy41_attn_seg_accumulate_fp32: invalid arguments "
        "(dim must be 256)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rows == 0) return ONECAT_OK;
  if (desc->acc_o == nullptr || desc->acc_ml == nullptr ||
      desc->seg_o == nullptr || desc->seg_ml == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_attn_seg_accumulate_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "attn_seg_accumulate");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t npairs = static_cast<int64_t>(desc->rows) * desc->heads;
  const int32_t blocks =
      static_cast<int32_t>((npairs + kAccumWarps - 1) / kAccumWarps);
  attn_seg_accumulate_kernel<<<blocks, kAccumThreads, 0, cu_stream>>>(
      desc->acc_o, desc->acc_ml, desc->seg_o, desc->seg_ml, desc->rows,
      desc->heads, desc->dim, desc->reset);
  return check_kernel_launch("attn_seg_accumulate_kernel");
}

OnecatStatus onecat_hy41_attn_seg_finalize_fp16(
    const OnecatHy41AttnSegFinalizeDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_attn_seg_finalize_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rows < 0 || desc->heads <= 0 || desc->dim != kSegDim) {
    onecat::detail::set_last_error(
        "onecat_hy41_attn_seg_finalize_fp16: invalid arguments "
        "(dim must be 256)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rows == 0) return ONECAT_OK;
  if (desc->acc_o == nullptr || desc->acc_ml == nullptr ||
      desc->out == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_attn_seg_finalize_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "attn_seg_finalize");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t blocks =
      static_cast<int32_t>(static_cast<int64_t>(desc->rows) * desc->heads);
  attn_seg_finalize_kernel<<<blocks, 256, 0, cu_stream>>>(
      desc->acc_o, desc->acc_ml, desc->gate_logits, desc->out, desc->rows,
      desc->heads, desc->dim);
  return check_kernel_launch("attn_seg_finalize_kernel");
}

}  // extern "C"
