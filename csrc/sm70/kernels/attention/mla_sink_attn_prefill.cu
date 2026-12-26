// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 Tiled Tensor-Core MLA Sink Attention Prefill Kernel.
// One CTA per (head, 32-query tile), 2 warps (one 16-row WMMA tile per warp):
//   - Q tile [32,256] staged in shared memory (padded rows).
//   - K (k_nope 192 + k_pe 64) and V loaded directly from kv_b/k_pe into WMMA
//     fragments (K = two col_major global loads per 16-dim step: kv_b k_nope
//     and shared k_pe; V = row_major global load from kv_b + 192), so the hot
//     loop needs no block-wide barriers and no K/V staging.
//   - Two-pass softmax: pass A computes the exact row max/denominator with the
//     learnable sink logit in the denominator (sink dropped from the value
//     sum); pass B recomputes scores and accumulates P*V with WMMA.
//   - Supports causal + sliding window (mask_mode 0), explicit per-query
//     selection lists (mask_mode 2 via selection bitset workspace), absolute
//     q_positions/k_pos_offset, and the optional sigmoid(gate_logits) epilogue.
//   - A CTA whose key range is shorter than 32 keys (first tiles / tiny
//     prompts) runs a compact exact scalar path; the final partial key tile is
//     handled by an overlapping full-width tile with duplicate masking so all
//     WMMA global loads stay inside kv_b/k_pe.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

#include <mma.h>

#include <atomic>
#include <mutex>

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;
namespace wmma = nvcuda::wmma;

constexpr int kQDim = 256;
constexpr int kNope = 192;
constexpr int kRope = 64;
constexpr int kV = 256;
constexpr int kKvB = kNope + kV;  // 448
constexpr int kBM = 32;
constexpr int kBN = 32;
constexpr int kWarps = 2;
constexpr int kThreads = kWarps * 32;
constexpr int kQStride = kQDim + 16;  // 272 halfs (544 B, 32 B aligned, +8 banks/row)
constexpr int kSStride = kBN + 4;     // 36 floats
constexpr int kPStride = kBN + 8;     // 40 halfs

struct alignas(32) HybridPrefillSmem {
  alignas(32) __half q[kBM][kQStride];            // 17,408 B
  alignas(32) float scores[kWarps][16][kSStride]; //  4,608 B
  alignas(32) __half p[kWarps][16][kPStride];     //  2,560 B
  alignas(32) float otile[kWarps][16][16];        //  2,048 B
  alignas(32) float ohi[kWarps][16][128];         // 16,384 B (V dims 128..255)
  int32_t qpos[kBM];                              //    128 B
  int32_t kpos[kBN];                              //    128 B (small-range path)
  int32_t rows;                                   //      4 B
  int32_t p_lo;                                   //      4 B
  int32_t p_hi;                                   //      4 B
  float sink;                                     //      4 B
};
static_assert(sizeof(HybridPrefillSmem) <= 48u * 1024u,
              "HybridPrefillSmem must allow 2 CTAs/SM");

__global__ __launch_bounds__(256, 4) void sel_bitset_build_kernel(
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

__device__ __forceinline__ bool prefill_key_allowed(
    const uint64_t* __restrict__ sel_bits, int32_t bits_words, int32_t mask_mode,
    int32_t k_pos_offset, int32_t k_end, int32_t window, bool row_ok,
    int32_t qpos_r, int32_t p, int32_t local_row) {
  if (!row_ok || p < 0) return false;
  if (p < k_pos_offset || p > k_end) return false;
  if (mask_mode == 0) {
    if (p > qpos_r) return false;
    if (window > 0 && qpos_r - p >= window) return false;
    return true;
  }
  if (p > qpos_r) return false;
  const uint64_t w =
      __ldg(sel_bits + static_cast<size_t>(local_row) * bits_words + (p >> 6));
  return ((w >> (p & 63)) & 1ULL) != 0ULL;
}

// `kSeg`: segmented DSA prefill mode over one key segment [k_pos_offset,
// k_pos_offset+kv_len) for short query chunks (num_tokens < 96): sink is
// seeded only when inject_sink != 0 (else m=-INFINITY,l=0), gate is skipped,
// normalized FP16 segment output is written to `out`, and raw per-(row,head)
// (m,l) pairs are stored into `seg_ml`.
template <bool kSeg>
__global__ __launch_bounds__(kThreads, 3) void mla_sink_prefill_flash_v100_kernel(
    const __half* __restrict__ q, const __half* __restrict__ kv_b,
    const __half* __restrict__ k_pe, const float* __restrict__ sink,
    const __half* __restrict__ gate, __half* __restrict__ out,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ sel_bits_i32, int32_t mask_mode,
    int32_t num_tokens, int32_t num_heads, int32_t kv_len,
    int32_t k_pos_offset, int32_t ring_len, int32_t window, float scale,
    float* __restrict__ seg_ml, int32_t inject_sink) {
  extern __shared__ __align__(32) unsigned char smem_raw[];
  HybridPrefillSmem& sm = *reinterpret_cast<HybridPrefillSmem*>(smem_raw);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t head = static_cast<int32_t>(blockIdx.x);
  const int32_t qb =
      static_cast<int32_t>(gridDim.y) - 1 - static_cast<int32_t>(blockIdx.y);
  const int32_t q0 = qb * kBM;
  const int32_t rows = min(kBM, num_tokens - q0);
  const int32_t k_end = k_pos_offset + kv_len - 1;
  const uint64_t* sel_bits = reinterpret_cast<const uint64_t*>(sel_bits_i32);
  const int32_t bits_words = (k_end >= 0) ? ((k_end + 64) >> 6) : 1;

  if (tid == 0) {
    sm.sink = (sink != nullptr) ? __ldg(sink + head) : 0.0f;
    sm.rows = rows;
  }
  for (int32_t r = tid; r < kBM; r += kThreads) {
    int32_t qp = -1;
    if (r < rows) {
      qp = (q_positions != nullptr)
               ? __ldg(q_positions + q0 + r)
               : (k_pos_offset + kv_len - num_tokens + q0 + r);
    }
    sm.qpos[r] = qp;
  }
  for (int32_t idx = tid; idx < kBM * 32; idx += kThreads) {
    const int32_t r = idx >> 5;
    const int32_t u = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < rows) {
      const __half* qr =
          q + (static_cast<size_t>(q0 + r) * num_heads + head) * kQDim;
      val = __ldg(reinterpret_cast<const uint4*>(qr) + u);
    }
    reinterpret_cast<uint4*>(sm.q[r])[u] = val;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t qmin = 0x7fffffff, qmax = -1;
    for (int32_t r = 0; r < rows; ++r) {
      const int32_t p = sm.qpos[r];
      if (p < qmin) qmin = p;
      if (p > qmax) qmax = p;
    }
    int32_t p_lo = k_pos_offset;
    if (mask_mode == 0 && window > 0) {
      const int32_t wlo = qmin - window + 1;
      if (wlo > p_lo) p_lo = wlo;
    }
    if (p_lo < 0) p_lo = 0;
    int32_t p_hi = min(k_end, qmax);
    sm.p_lo = p_lo;
    sm.p_hi = p_hi;
  }
  __syncthreads();
  const int32_t p_lo = sm.p_lo;
  const int32_t p_hi = sm.p_hi;
  const int32_t rows_s = sm.rows;
  const float sink_val = sm.sink;

  const int32_t rloc = lane >> 1;
  const int32_t half = lane & 1;
  const int32_t row_g = warp * 16 + rloc;
  const int32_t qpos_r = sm.qpos[row_g];
  const bool row_ok = row_g < rows_s;
  const int32_t local_row = q0 + row_g;
  const int32_t kld = num_heads * kKvB;  // key stride (halfs) in kv_b

  auto write_8 = [&](int32_t t, size_t off, const float y[8]) {
    float v[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) v[i] = y[i];
    if constexpr (kSeg) {
      // Normalized FP32 segment output (no gate).
      float* of = reinterpret_cast<float*>(out);
      *reinterpret_cast<float4*>(of + off) =
          make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(of + off + 4) =
          make_float4(v[4], v[5], v[6], v[7]);
    } else {
      if (gate != nullptr) {
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + off));
        const __half* gh = reinterpret_cast<const __half*>(&gv);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i)
          v[i] *= sigmoid_f32(__half2float(gh[i]));
      }
      uint4 ov;
      __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) oh[i] = __float2half_rn(v[i]);
      *reinterpret_cast<uint4*>(out + off) = ov;
    }
    (void)t;
  };

  const int32_t range = p_hi - p_lo + 1;

  // ======================= Small key-range path (< 32 keys) ===================
  if (range < kBN) {
    const int32_t warp_row0 = warp * 16;
    for (int32_t r = 0; r < 16; ++r) {
      const int32_t rg = warp_row0 + r;
      if (rg >= rows_s) break;
      const int32_t qpr = sm.qpos[rg];
      const int32_t lrow = q0 + rg;
      const bool rok = true;
      // Scores: lane handles 8 of the 256 Q/K dims.
      for (int32_t key = 0; key < range; ++key) {
        const int32_t p = p_lo + key;
        float s = -INFINITY;
        if (prefill_key_allowed(sel_bits, bits_words, mask_mode, k_pos_offset,
                                k_end, window, rok, qpr, p, lrow)) {
          const int32_t slot = p - k_pos_offset;
          const __half* kr =
              kv_b + (static_cast<size_t>(slot) * num_heads + head) * kKvB;
          const __half* kpr = k_pe + static_cast<size_t>(slot) * kRope;
          float dot = 0.0f;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t d = lane * 8 + i;
            const float qv = __half2float(sm.q[rg][d]);
            const float kv = (d < kNope) ? __half2float(__ldg(kr + d))
                                         : __half2float(__ldg(kpr + (d - kNope)));
            dot = fmaf(qv, kv, dot);
          }
          s = warp_reduce_sum(dot) * scale;
        }
        if (lane == 0) sm.scores[warp][r][key] = s;
      }
      __syncwarp();
      // Row max/denominator incl. sink (only when the sink is injected for
      // segmented mode); P into sm.p.
      const float sink_r = sink_val;
      const bool seed_sink = !kSeg || (inject_sink != 0);
      float m = -INFINITY;
      if (lane == 0) {
        for (int32_t key = 0; key < range; ++key)
          m = fmaxf(m, sm.scores[warp][r][key]);
        if (seed_sink) m = fmaxf(m, sink_r);
      }
      m = __shfl_sync(0xffffffffu, m, 0);
      const bool any_key = (m > -INFINITY);
      float L = 0.0f;
      if (any_key) {
        for (int32_t key = lane; key < range; key += 32) {
          L += expf(sm.scores[warp][r][key] - m);
        }
        L = warp_reduce_sum(L);
        if (lane == 0 && seed_sink) L += expf(sink_r - m);
      }
      if (lane == 0) {
        if constexpr (kSeg) {
          const int32_t t = q0 + rg;
          float2* dst = reinterpret_cast<float2*>(
              seg_ml + (static_cast<size_t>(t) * num_heads + head) * 2);
          *dst = make_float2(any_key ? m : -1e30f, any_key ? L : 0.0f);
        }
        if (any_key) {
          const float invL = 1.0f / L;
          for (int32_t key = 0; key < range; ++key)
            sm.p[warp][r][key] = __float2half_rn(expf(sm.scores[warp][r][key] - m) * invL);
        } else {
          for (int32_t key = 0; key < range; ++key)
            sm.p[warp][r][key] = __float2half_rn(0.0f);
        }
        for (int32_t key = range; key < kBN; ++key)
          sm.p[warp][r][key] = __float2half_rn(0.0f);
      }
      __syncwarp();
      // O: lane handles 8 V dims across all keys.
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int32_t key = 0; key < range; ++key) {
        const float pv = __half2float(sm.p[warp][r][key]);
        if (pv == 0.0f) continue;
        const int32_t slot = (p_lo + key) - k_pos_offset;
        const __half* vr =
            kv_b + (static_cast<size_t>(slot) * num_heads + head) * kKvB +
            kNope + lane * 8;
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vr));
        const __half* vh = reinterpret_cast<const __half*>(&vv);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i)
          acc[i] = fmaf(pv, __half2float(vh[i]), acc[i]);
      }
      const int32_t t = q0 + rg;
      const size_t off =
          (static_cast<size_t>(t) * num_heads + head) * kV + lane * 8;
      write_8(t, off, acc);
    }
    return;
  }

  // ======================= Full-width WMMA path (range >= 32) ==================
  auto compute_scores = [&](int32_t base) {
    const int32_t slot_base = base - k_pos_offset;
    const __half* kb0 =
        kv_b + (static_cast<size_t>(slot_base) * num_heads + head) * kKvB;
    const __half* kp0 = k_pe + static_cast<size_t>(slot_base) * kRope;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
    const int32_t row0 = warp * 16;
#pragma unroll 4
    for (int32_t kk = 0; kk < 12; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, &sm.q[row0][kk * 16], kQStride);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb1;
      wmma::load_matrix_sync(fb0, kb0 + kk * 16, kld);
      wmma::load_matrix_sync(fb1, kb0 + 16 * kld + kk * 16, kld);
      wmma::mma_sync(c0, fa, fb0, c0);
      wmma::mma_sync(c1, fa, fb1, c1);
    }
#pragma unroll 2
    for (int32_t kk = 0; kk < 4; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, &sm.q[row0][kNope + kk * 16], kQStride);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb1;
      wmma::load_matrix_sync(fb0, kp0 + kk * 16, kRope);
      wmma::load_matrix_sync(fb1, kp0 + 16 * kRope + kk * 16, kRope);
      wmma::mma_sync(c0, fa, fb0, c0);
      wmma::mma_sync(c1, fa, fb1, c1);
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], c0, kSStride,
                            wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.scores[warp][0][16], c1, kSStride,
                            wmma::mem_row_major);
    __syncwarp();
  };

  // ---------------- Pass A: row max/denominator (sink included) ----------------
  const bool seed_sink = !kSeg || (inject_sink != 0);
  float m = (half == 0 && seed_sink) ? sink_val : -INFINITY;
  float l = (half == 0 && seed_sink) ? 1.0f : 0.0f;
  for (int32_t p0 = p_lo; p0 <= p_hi; p0 += kBN) {
    const bool partial = (p0 + kBN - 1 > p_hi);
    const int32_t base = partial ? (p_hi - (kBN - 1)) : p0;
    const int32_t mask_lo = partial ? p0 : base;
    compute_scores(base);
    const float* srow = &sm.scores[warp][rloc][0];
    float tile_max = -INFINITY;
#pragma unroll
    for (int32_t e = 0; e < 16; ++e) {
      const int32_t n = half * 16 + e;
      const int32_t p = base + n;
      if (p < mask_lo) continue;
      if (prefill_key_allowed(sel_bits, bits_words, mask_mode, k_pos_offset,
                              k_end, window, row_ok, qpos_r, p, local_row)) {
        tile_max = fmaxf(tile_max, srow[n] * scale);
      }
    }
    if (tile_max > -INFINITY) {
      float tile_sum = 0.0f;
#pragma unroll
      for (int32_t e = 0; e < 16; ++e) {
        const int32_t n = half * 16 + e;
        const int32_t p = base + n;
        if (p < mask_lo) continue;
        if (prefill_key_allowed(sel_bits, bits_words, mask_mode, k_pos_offset,
                                k_end, window, row_ok, qpos_r, p, local_row)) {
          tile_sum += expf(srow[n] * scale - tile_max);
        }
      }
      const float nm = fmaxf(m, tile_max);
      l = l * expf(m - nm) + tile_sum * expf(tile_max - nm);
      m = nm;
    }
  }
  const float mo = __shfl_xor_sync(0xffffffffu, m, 1);
  const float lo = __shfl_xor_sync(0xffffffffu, l, 1);
  float M = fmaxf(m, mo);
  float L = 0.0f;
  if (M > -INFINITY) {
    L = l * expf(m - M) + lo * expf(mo - M);
  }
  if (!(L > 0.0f)) {
    // No allowed keys and no injected sink: keep a finite empty state.
    M = -1e30f;
    L = 0.0f;
  }
  const float invL = (L > 0.0f) ? (1.0f / L) : 0.0f;

  // ---------------- Pass B: probabilities * V ----------------
  // V dims 0..127 accumulate in 8 register fragments (64 regs/thread); V dims
  // 128..255 accumulate in warp-private shared memory tiles so the kernel has
  // zero local/stack spill while still computing QK only once per key tile.
  for (int32_t idx = tid; idx < kWarps * 16 * 128; idx += kThreads) {
    reinterpret_cast<float*>(sm.ohi)[idx] = 0.0f;
  }
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
#pragma unroll
  for (int32_t nt = 0; nt < 8; ++nt) wmma::fill_fragment(acc[nt], 0.0f);

  for (int32_t p0 = p_lo; p0 <= p_hi; p0 += kBN) {
    const bool partial = (p0 + kBN - 1 > p_hi);
    const int32_t base = partial ? (p_hi - (kBN - 1)) : p0;
    const int32_t mask_lo = partial ? p0 : base;
    compute_scores(base);
    const int32_t slot_base = base - k_pos_offset;
    const float* srow = &sm.scores[warp][rloc][0];
    __half* prow = &sm.p[warp][rloc][0];
#pragma unroll
    for (int32_t e = 0; e < 16; ++e) {
      const int32_t n = half * 16 + e;
      const int32_t p = base + n;
      float pv = 0.0f;
      if (p >= mask_lo &&
          prefill_key_allowed(sel_bits, bits_words, mask_mode, k_pos_offset,
                              k_end, window, row_ok, qpos_r, p, local_row)) {
        pv = expf(srow[n] * scale - M) * invL;
      }
      prow[n] = __float2half_rn(pv);
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa0;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa1;
    wmma::load_matrix_sync(pa0, &sm.p[warp][0][0], kPStride);
    wmma::load_matrix_sync(pa1, &sm.p[warp][0][16], kPStride);
    const __half* vbase =
        kv_b + (static_cast<size_t>(slot_base) * num_heads + head) * kKvB +
        kNope;
#pragma unroll
    for (int32_t nt = 0; nt < 8; ++nt) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb1;
      wmma::load_matrix_sync(vb0, vbase + nt * 16, kld);
      wmma::load_matrix_sync(vb1, vbase + 16 * kld + nt * 16, kld);
      wmma::mma_sync(acc[nt], pa0, vb0, acc[nt]);
      wmma::mma_sync(acc[nt], pa1, vb1, acc[nt]);
    }
#pragma unroll 1
    for (int32_t nt = 0; nt < 8; ++nt) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> tmp;
      wmma::load_matrix_sync(tmp, &sm.ohi[warp][0][nt * 16], 128,
                             wmma::mem_row_major);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb1;
      wmma::load_matrix_sync(vb0, vbase + 128 + nt * 16, kld);
      wmma::load_matrix_sync(vb1, vbase + 16 * kld + 128 + nt * 16, kld);
      wmma::mma_sync(tmp, pa0, vb0, tmp);
      wmma::mma_sync(tmp, pa1, vb1, tmp);
      wmma::store_matrix_sync(&sm.ohi[warp][0][nt * 16], tmp, 128,
                              wmma::mem_row_major);
    }
    __syncwarp();
  }

  // ---------------- Epilogue: optional sigmoid gate + FP16 store ----------------
  const int32_t er = lane >> 1;
  const int32_t ec0 = (lane & 1) * 8;
  const int32_t erow = warp * 16 + er;
  if constexpr (kSeg) {
    // One writer per (row, head): the even lane of the (2-lane) row pair.
    if (half == 0 && erow < rows_s) {
      const int32_t t = q0 + erow;
      float2* dst = reinterpret_cast<float2*>(
          seg_ml + (static_cast<size_t>(t) * num_heads + head) * 2);
      *dst = make_float2(isfinite(M) ? M : -1e30f, L);
    }
  }
#pragma unroll
  for (int32_t nt = 0; nt < 8; ++nt) {
    wmma::store_matrix_sync(&sm.otile[warp][0][0], acc[nt], 16,
                            wmma::mem_row_major);
    __syncwarp();
    if (erow < rows_s) {
      const int32_t t = q0 + erow;
      const size_t off =
          (static_cast<size_t>(t) * num_heads + head) * kV + nt * 16 + ec0;
      float y[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) y[i] = sm.otile[warp][er][ec0 + i];
      write_8(t, off, y);
    }
    __syncwarp();
  }
  if (erow < rows_s) {
    const int32_t t = q0 + erow;
#pragma unroll 1
    for (int32_t nt = 0; nt < 8; ++nt) {
      const size_t off = (static_cast<size_t>(t) * num_heads + head) * kV +
                         (8 + nt) * 16 + ec0;
      float y[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i)
        y[i] = sm.ohi[warp][er][nt * 16 + ec0 + i];
      write_8(t, off, y);
    }
  }
}

std::atomic<uint32_t> g_smem_ready_mask{0u};
std::mutex g_smem_mutex;

bool ensure_prefill_kernel_attrs(int dev) {
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit != 0u && (g_smem_ready_mask.load(std::memory_order_acquire) & bit))
    return true;
  std::lock_guard<std::mutex> lock(g_smem_mutex);
  if (bit != 0u && (g_smem_ready_mask.load(std::memory_order_relaxed) & bit))
    return true;
  cudaError_t err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_kernel<false>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_kernel<true>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (bit != 0u) g_smem_ready_mask.fetch_or(bit, std::memory_order_release);
  return true;
}

}  // namespace

// Defined in mla_sink_attn_prefill_fast.cu: 12-warp raw-mma prefill path.
bool hy41_mla_sink_attn_prefill_fast_launch(
    const OnecatMlaSinkAttnPrefillDesc* desc, const uint64_t* sel_bits,
    int32_t bits_words, cudaStream_t cu_stream, int dev);

extern "C" {

OnecatStatus onecat_hy41_mla_sink_attn_prefill_fp16(
    const OnecatMlaSinkAttnPrefillDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_heads <= 0 || desc->kv_len < 0 ||
      desc->sel_stride < 0 || desc->window < 0 || desc->ring_len != 0 ||
      desc->qk_nope_dim != kNope || desc->qk_rope_dim != kRope ||
      desc->v_head_dim != kV ||
      (desc->mask_mode != 0 && desc->mask_mode != 2) ||
      !(desc->scale > 0.0f)) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_fp16: invalid arguments "
        "(ring_len must be 0 for the tiled prefill path)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->q == nullptr || desc->out == nullptr || desc->sink == nullptr ||
      (desc->kv_len > 0 &&
       (desc->kv_b == nullptr || desc->k_pe == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_fp16: null pointer");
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
          "onecat_hy41_mla_sink_attn_prefill_fp16: mask_mode 2 needs "
          "sel_idx/sel_count/workspace");
      return ONECAT_ERR_INVALID_ARG;
    }
    const uint64_t need =
        static_cast<uint64_t>(desc->num_tokens) * static_cast<uint64_t>(words) *
        8u;
    if (desc->workspace_bytes < need) {
      onecat::detail::set_last_error(
          "onecat_hy41_mla_sink_attn_prefill_fp16: workspace too small");
      return ONECAT_ERR_OOM;
    }
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "mla_prefill");
  }
  if (!ensure_prefill_kernel_attrs(dev)) {
    onecat::detail::set_last_error(
        "onecat_hy41_mla_sink_attn_prefill_fp16: smem attribute failed");
    return ONECAT_ERR_CUDA;
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->mask_mode == 2 && desc->kv_len > 0) {
    const int32_t blocks = (desc->num_tokens + 255) / 256;
    sel_bitset_build_kernel<<<blocks, 256, 0, cu_stream>>>(
        desc->sel_idx, desc->sel_count,
        static_cast<uint64_t*>(desc->workspace), desc->num_tokens,
        desc->sel_stride, words, static_cast<int32_t>(k_end64));
    OnecatStatus bst = check_kernel_launch("sel_bitset_build_kernel");
    if (bst != ONECAT_OK) return bst;
  }
  if (desc->num_tokens >= 96 &&
      hy41_mla_sink_attn_prefill_fast_launch(
          desc, reinterpret_cast<const uint64_t*>(desc->workspace), words,
          cu_stream, dev)) {
    return check_kernel_launch("mla_sink_prefill_flash_v100_fast_kernel");
  }
  const dim3 grid(static_cast<unsigned>(desc->num_heads),
                  static_cast<unsigned>((desc->num_tokens + kBM - 1) / kBM), 1u);
  mla_sink_prefill_flash_v100_kernel<false>
      <<<grid, kThreads, sizeof(HybridPrefillSmem), cu_stream>>>(
          static_cast<const __half*>(desc->q),
          static_cast<const __half*>(desc->kv_b),
          static_cast<const __half*>(desc->k_pe), desc->sink,
          static_cast<const __half*>(desc->gate_logits),
          static_cast<__half*>(desc->out), desc->q_positions,
          static_cast<const int32_t*>(desc->workspace), desc->mask_mode,
          desc->num_tokens, desc->num_heads, desc->kv_len, desc->k_pos_offset,
          desc->ring_len, desc->window, desc->scale, nullptr, 0);
  return check_kernel_launch("mla_sink_prefill_flash_v100_kernel");
}

}  // extern "C"

// Segmented scalar prefill launcher for short query chunks (num_tokens < 96).
// Declared/used by mla_sink_attn_seg.cu.
bool hy41_mla_sink_attn_prefill_seg_scalar_launch(
    const OnecatHy41MlaPrefillSegDesc* desc, const uint64_t* sel_bits,
    int32_t bits_words, cudaStream_t cu_stream, int dev) {
  (void)bits_words;
  if (!ensure_prefill_kernel_attrs(dev)) return false;
  const dim3 grid(static_cast<unsigned>(desc->num_heads),
                  static_cast<unsigned>((desc->num_tokens + kBM - 1) / kBM), 1u);
  mla_sink_prefill_flash_v100_kernel<true>
      <<<grid, kThreads, sizeof(HybridPrefillSmem), cu_stream>>>(
          static_cast<const __half*>(desc->q),
          static_cast<const __half*>(desc->kv_b),
          static_cast<const __half*>(desc->k_pe), desc->sink, nullptr,
          static_cast<__half*>(desc->out), desc->q_positions,
          reinterpret_cast<const int32_t*>(sel_bits), desc->mask_mode,
          desc->num_tokens, desc->num_heads, desc->kv_len, desc->k_pos_offset,
          desc->ring_len, desc->window, desc->scale, desc->seg_ml,
          desc->inject_sink);
  return true;
}
