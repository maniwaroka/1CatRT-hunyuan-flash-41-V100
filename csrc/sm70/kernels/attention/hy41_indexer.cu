// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 Compressed IndexPool SM70 Kernels (M1.5):
//   - onecat_hy41_indexer_pool_fp16       gated 4-token pool + RMSNorm + tail-64 RoPE
//   - onecat_hy41_indexer_score_accum_fp32 16-head relu(dot)*hw accumulation
//   - onecat_hy41_indexer_select_fp16     causal top-511 pool select + own tail
// All FP32 math, FP16 pooled output. Zero local-memory spills.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"
#include "kernels/common/sm70_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

constexpr int kIdxDim = 128;
constexpr int kIdxKpool = 4;
constexpr int kSelThreads = 256;

// One CTA per 4-token group; one thread per channel d.
__global__ __launch_bounds__(128, 4) void hy41_indexer_pool_kernel(
    const half* __restrict__ ik, const float* __restrict__ w_value,
    const float* __restrict__ w_gate, const float* __restrict__ ape,
    const float* __restrict__ key_norm, const float* __restrict__ cos_sin_cache,
    half* __restrict__ pooled, int32_t num_groups, int32_t pool_start_index,
    float eps) {
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  if (g >= num_groups) return;
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  __shared__ float s_ik[kIdxKpool][kIdxDim];
  __shared__ float s_y[kIdxDim];
  __shared__ float s_red[4];

  const half* ik_g = ik + static_cast<size_t>(g) * kIdxKpool * kIdxDim;
#pragma unroll
  for (int k = 0; k < kIdxKpool; ++k) {
    s_ik[k][d] = __half2float(__ldg(ik_g + k * kIdxDim + d));
  }
  __syncthreads();

  const float* wv_row = w_value + static_cast<size_t>(d) * kIdxDim;
  const float* wg_row = w_gate + static_cast<size_t>(d) * kIdxDim;
  float iv[kIdxKpool] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ig[kIdxKpool] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t j = 0; j < kIdxDim; ++j) {
    const float wv = __ldg(wv_row + j);
    const float wg = __ldg(wg_row + j);
#pragma unroll
    for (int k = 0; k < kIdxKpool; ++k) {
      const float x = s_ik[k][j];
      iv[k] = fmaf(x, wv, iv[k]);
      ig[k] = fmaf(x, wg, ig[k]);
    }
  }
  float lg[kIdxKpool];
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < kIdxKpool; ++k) {
    lg[k] = ig[k] + __ldg(ape + k * kIdxDim + d);
    mx = fmaxf(mx, lg[k]);
  }
  float pr[kIdxKpool];
  float den = 0.0f;
#pragma unroll
  for (int k = 0; k < kIdxKpool; ++k) {
    pr[k] = expf(lg[k] - mx);
    den += pr[k];
  }
  float y = 0.0f;
  const float inv_den = 1.0f / den;
#pragma unroll
  for (int k = 0; k < kIdxKpool; ++k) {
    y = fmaf(pr[k] * inv_den, iv[k], y);
  }

  float ss = warp_reduce_sum(y * y);
  if ((d & 31) == 0) s_red[d >> 5] = ss;
  __syncthreads();
  const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
  const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kIdxDim)) + eps);
  s_y[d] = y * inv_rms * __ldg(key_norm + d);
  __syncthreads();

  half* out = pooled + static_cast<size_t>(g) * kIdxDim;
  const int32_t pos = (pool_start_index + g) * kIdxKpool;
  if (d < kIdxDim - 64) {
    out[d] = __float2half_rn(s_y[d]);
  } else {
    const int32_t t = d - (kIdxDim - 64);
    const int32_t i = t >> 1;
    const float* cs = cos_sin_cache + static_cast<size_t>(pos) * 64;
    const float c = __ldg(cs + i);
    const float s = __ldg(cs + 32 + i);
    const float y0 = s_y[kIdxDim - 64 + 2 * i];
    const float y1 = s_y[kIdxDim - 64 + 2 * i + 1];
    const float val = (t & 1) ? (y0 * s + y1 * c) : (y0 * c - y1 * s);
    out[d] = __float2half_rn(val);
  }
}

__global__ __launch_bounds__(256, 4) void hy41_indexer_score_accum_kernel(
    const float* __restrict__ tmp, const float* __restrict__ hw,
    float* __restrict__ scores, int64_t total, int32_t n, int32_t head,
    float scale) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const int64_t m = i / n;
    const float v = fmaxf(__ldg(tmp + i), 0.0f) *
                    __ldg(hw + m * 16 + head) * scale;
    if (head == 0) {
      scores[i] = v;
    } else {
      scores[i] = __ldg(scores + i) + v;
    }
  }
}

// Fused 16-head score epilogue for small-query (T<=8 decode/verify) paths:
// tmp is [num_queries*16, n_pools] F32 (row = q*16+h), hw [num_queries,16];
// scores[q,p] overwritten with the sequential head-0..15 accumulation using the
// same per-head multiply/add order as 16 legacy score_accum calls.
__global__ __launch_bounds__(256, 4) void hy41_indexer_score_fused_kernel(
    const float* __restrict__ tmp, const float* __restrict__ hw,
    float* __restrict__ scores, int32_t num_queries, int32_t n_pools,
    float hw_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t p = static_cast<int32_t>(blockIdx.x) * 256 +
                    static_cast<int32_t>(threadIdx.x);
  if (m >= num_queries || p >= n_pools) return;
  const float* tbase =
      tmp + static_cast<size_t>(m) * 16u * static_cast<size_t>(n_pools) + p;
  const float* hwrow = hw + static_cast<size_t>(m) * 16u;
  float acc = 0.0f;
#pragma unroll
  for (int h = 0; h < 16; ++h) {
    const float v = __fmul_rn(
        __fmul_rn(fmaxf(__ldg(tbase + static_cast<size_t>(h) * n_pools), 0.0f),
                  __ldg(hwrow + h)),
        hw_scale);
    acc = (h == 0) ? v : __fadd_rn(acc, v);
  }
  scores[static_cast<size_t>(m) * n_pools + p] = acc;
}

// One CTA per query. O(N) radix top-k selection: a 4-pass byte histogram over
// order-preserving float keys finds the k-th largest causal pool score, then
// the chosen set (all scores strictly above the threshold + the lowest pool
// ids among ties at the threshold) is marked in a shared 32-bit bitset and
// emitted ascending. All block-wide reductions/prefixes/emission are parallel
// (warp scans + chunked pool emission), so the kernel work is O(N) and the
// per-call fixed overhead stays sub-50us. Ties prefer the lower pool id; NaN
// scores are not selectable (matching the legacy comparison); -0.0
// canonicalizes to +0.0.
__device__ __forceinline__ uint32_t idx_float_sort_key(float v) {
  if (v == 0.0f) v = 0.0f;  // -0.0 == +0.0 tie-break by pool id
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block-wide exclusive prefix sum over the 256 threads; total lands in
// s_warp[8]. Uses two block barriers, so every thread must call it.
__device__ __forceinline__ int32_t idx_block_excl_scan_i32(int32_t v,
                                                           int32_t* s_warp) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  int32_t x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t o = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += o;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t a = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t t = s_warp[w];
      s_warp[w] = a;
      a += t;
    }
    s_warp[8] = a;
  }
  __syncthreads();
  return s_warp[warp] + (x - v);
}

__global__ __launch_bounds__(kSelThreads, 2) void hy41_indexer_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ positions,
    int32_t* __restrict__ sel_idx, int32_t* __restrict__ sel_count,
    int32_t num_queries, int32_t n_pools, int32_t max_sel,
    int32_t n_top_pool, int32_t kpool) {
  extern __shared__ uint32_t s_bits[];
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ uint32_t s_total;
  __shared__ int32_t s_iscan[9];
  __shared__ int32_t s_choose;
  __shared__ int32_t s_rem;
  __shared__ int32_t s_count;

  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= num_queries) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t pos = __ldg(positions + m);

  int32_t n_causal = pos / kpool;
  if (n_causal > n_pools) n_causal = n_pools;
  if (n_causal < 0) n_causal = 0;
  const int32_t g0 = (pos / kpool) * kpool;
  int32_t tail_n = pos - g0 + 1;
  if (tail_n < 0) tail_n = 0;
  if (tail_n > max_sel) tail_n = max_sel;
  int32_t max_k = (max_sel - tail_n) / kpool;
  if (max_k < 0) max_k = 0;
  int32_t k = n_top_pool < n_causal ? n_top_pool : n_causal;
  if (k > max_k) k = max_k;

  const int32_t n_words = (n_causal + 31) >> 5;
  for (int32_t w = tid; w < n_words; w += kSelThreads) s_bits[w] = 0u;
  __syncthreads();

  uint32_t threshold = 0u;
  int32_t need_eq = 0;
  bool have_threshold = false;
  const float* srow = scores + static_cast<size_t>(m) * n_pools;

  if (k > 0 && n_causal > 0) {
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    int32_t rank = k;
    bool valid = true;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - 8 * pass;
      s_hist[tid] = 0u;  // kSelThreads == 256
      __syncthreads();
      for (int32_t p = tid; p < n_causal; p += kSelThreads) {
        const float v = __ldg(srow + p);
        if (v != v) continue;  // NaN is never selected
        const uint32_t key = idx_float_sort_key(v);
        if (pass > 0 && (key & mask) != prefix) continue;
        atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      // Parallel suffix scan of the 256 histogram buckets (highest byte
      // first): thread tid handles bucket b = 255 - tid.
      const uint32_t v = s_hist[255 - tid];
      uint32_t inc = v;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t o = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += o;
      }
      if (lane == 31) s_wsum[warp] = inc;
      __syncthreads();
      if (tid == 0) {
        uint32_t a = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const uint32_t t = s_wsum[w];
          s_wsum[w] = a;
          a += t;
        }
        s_total = a;
        s_choose = -1;
      }
      __syncthreads();
      int32_t r = rank;
      if (pass == 0 && s_total < static_cast<uint32_t>(r)) {
        r = static_cast<int32_t>(s_total);  // fewer finite keys than k
      }
      if (r > 0) {
        const uint32_t suff = s_wsum[warp] + inc;
        const uint32_t excl = suff - v;
        if (excl < static_cast<uint32_t>(r) && suff >= static_cast<uint32_t>(r)) {
          s_choose = 255 - tid;
          s_rem = r - static_cast<int32_t>(excl);
        }
      }
      __syncthreads();
      const int32_t chosen = s_choose;
      if (chosen < 0) {
        valid = false;
        break;
      }
      prefix |= static_cast<uint32_t>(chosen) << shift;
      mask |= 0xFFu << shift;
      rank = s_rem;
    }
    if (valid) {
      threshold = prefix;
      need_eq = rank;
      have_threshold = true;
    }
  }

  if (have_threshold) {
    const int32_t chunk = (n_causal + kSelThreads - 1) / kSelThreads;
    const int32_t lo = tid * chunk;
    const int32_t hi = min(n_causal, lo + chunk);
    int32_t my_eq = 0;
    for (int32_t p = lo; p < hi; ++p) {
      const float v = __ldg(srow + p);
      if (v != v) continue;
      const uint32_t key = idx_float_sort_key(v);
      if (key > threshold) {
        atomicOr(&s_bits[p >> 5], 1u << (p & 31));
      } else if (key == threshold) {
        ++my_eq;
      }
    }
    const int32_t before = idx_block_excl_scan_i32(my_eq, s_iscan);
    int32_t quota = need_eq - before;
    if (quota > 0 && my_eq > 0) {
      for (int32_t p = lo; p < hi && quota > 0; ++p) {
        const float v = __ldg(srow + p);
        if (v != v) continue;
        if (idx_float_sort_key(v) == threshold) {
          atomicOr(&s_bits[p >> 5], 1u << (p & 31));
          --quota;
        }
      }
    }
  }
  __syncthreads();

  // Chunked ascending emission: each thread owns a contiguous pool chunk;
  // a block prefix gives its output offset in pool tokens (kpool per pool).
  const int32_t chunk = (n_causal + kSelThreads - 1) / kSelThreads;
  const int32_t lo = tid * chunk;
  const int32_t hi = min(n_causal, lo + chunk);
  int32_t my_sel = 0;
  for (int32_t p = lo; p < hi; ++p) {
    if ((s_bits[p >> 5] >> (p & 31)) & 1u) ++my_sel;
  }
  const int32_t pool_before = idx_block_excl_scan_i32(my_sel, s_iscan);
  const int32_t total_pools = s_iscan[8];
  int32_t* out = sel_idx + static_cast<size_t>(m) * max_sel;
  int32_t wpos = pool_before * kpool;
  for (int32_t p = lo; p < hi; ++p) {
    if (!((s_bits[p >> 5] >> (p & 31)) & 1u)) continue;
    const int32_t base = p * kpool;
    for (int t = 0; t < kpool; ++t) {
      if (wpos < max_sel) out[wpos++] = base + t;
    }
  }
  if (tid == 0) {
    int32_t count = total_pools * kpool;
    for (int32_t t = g0; t <= pos; ++t) {
      if (count < max_sel) out[count++] = t;
    }
    sel_count[m] = count;
    s_count = count;
  }
  __syncthreads();
  const int32_t cnt = s_count;
  for (int32_t i = cnt + tid; i < max_sel; i += kSelThreads) out[i] = -1;
}

// Fused H=16 FP16 IndexPool scorer: scores[q,p] =
//   sum_{h=0..15} relu(iq[q,h] . pooled[p]) * hw[q,h] * hw_scale
// One CTA (256 threads) scores four query rows against 128 pooled keys using
// HMMA884 m8n8k4 (FP16 inputs, FP32 accumulators), so the [T,16,n_pools] FP32
// per-head temporary never leaves registers. K is loaded once per four query
// rows and shared by the two 2-row warp groups.
__global__ __launch_bounds__(256, 2) void hy41_indexer_score_hmma_kernel(
    const half* __restrict__ q, const half* __restrict__ keys,
    const float* __restrict__ hw, float* __restrict__ scores,
    int32_t num_queries, int32_t n_pools, float hw_scale) {
  constexpr int kH = 16;
  constexpr int kD = 128;
  constexpr int kKTile = 128;
  constexpr int kLD = kD + 8;
  constexpr int kHeadGroups = 2;
  constexpr int kQsRows = 16;

  __shared__ alignas(16) half ks[kKTile][kLD];
  __shared__ union {
    alignas(16) half qs[4][kQsRows][64];
    float wscores[4][kHeadGroups][kKTile];
  } s_u;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int token_pair = wid >> 2;      // 0 -> rows 0,1; 1 -> rows 2,3
  const int local_wid = wid & 3;
  const int wm = local_wid >> 1;        // head group (0..1)
  const int wn = local_wid & 1;         // key half (0..1)
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int q_row = wm * 8 + r;
  const int q_swz = (q_row & 7) << 3;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int j0 = wn * 32 + qp * 8 + col_a;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kKTile;
  const int32_t tok_base = static_cast<int32_t>(blockIdx.y) * 4;
  const int32_t tok0 = tok_base + token_pair * 2;
  const int32_t tok1 = tok0 + 1;
  const int slot0 = token_pair * 2;
  const int slot1 = slot0 + 1;
  const bool lane_has_w = (wm < kHeadGroups) && ((wm * 8 + row_a) < kH);

  // K tile: 128 pooled keys x 128 FP16 dims, zero-padded beyond n_pools.
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 256;
    const int j = i >> 3;
    const int c = (i & 7) << 4;
    const int64_t gp = col0 + j;
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    if (gp < n_pools) {
      const half* row = keys + static_cast<size_t>(gp) * kD + c;
      v0 = __ldg(reinterpret_cast<const uint4*>(row));
      v1 = __ldg(reinterpret_cast<const uint4*>(row + 8));
    }
    *reinterpret_cast<uint4*>(&ks[j][c]) = v0;
    *reinterpret_cast<uint4*>(&ks[j][c + 8]) = v1;
  }

  // Q first half (dims 0..63) for four query rows into swizzled shared memory.
  uint4 qn[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int idx = tid + u * 256;
    const int slot = idx >> 7;
    const int h = (idx >> 3) & 15;
    const int c = (idx & 7) << 3;
    const int swz = c ^ ((h & 7) << 3);
    const int32_t tok = tok_base + slot;
    const half* row = (tok < num_queries)
                          ? (q + static_cast<size_t>(tok) * kH * kD +
                             static_cast<size_t>(h) * kD + c)
                          : nullptr;
    const uint4 v = row ? __ldg(reinterpret_cast<const uint4*>(row))
                        : make_uint4(0u, 0u, 0u, 0u);
    qn[u] = row ? __ldg(reinterpret_cast<const uint4*>(row + 64))
                : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_u.qs[slot][h][swz]) = v;
  }
  __syncthreads();

  float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};
  if (wm < kHeadGroups) {
#pragma unroll
    for (int k = 0; k < 64; k += 8) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(
          &s_u.qs[slot0][q_row][k ^ q_swz]);
      const uint4 a1 = *reinterpret_cast<const uint4*>(
          &s_u.qs[slot1][q_row][k ^ q_swz]);
      const uint4 b0 = *reinterpret_cast<const uint4*>(&ks[b_row][k]);
      const uint4 b1 = *reinterpret_cast<const uint4*>(&ks[b_row + 64][k]);
      ONECAT_SM70_MMA_M8N8K4_F32(c00[0], c00[1], c00[2], c00[3], c00[4],
                                 c00[5], c00[6], c00[7], a0.x, a0.y, b0.x,
                                 b0.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c01[0], c01[1], c01[2], c01[3], c01[4],
                                 c01[5], c01[6], c01[7], a0.x, a0.y, b1.x,
                                 b1.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c10[0], c10[1], c10[2], c10[3], c10[4],
                                 c10[5], c10[6], c10[7], a1.x, a1.y, b0.x,
                                 b0.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c11[0], c11[1], c11[2], c11[3], c11[4],
                                 c11[5], c11[6], c11[7], a1.x, a1.y, b1.x,
                                 b1.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c00[0], c00[1], c00[2], c00[3], c00[4],
                                 c00[5], c00[6], c00[7], a0.z, a0.w, b0.z,
                                 b0.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c01[0], c01[1], c01[2], c01[3], c01[4],
                                 c01[5], c01[6], c01[7], a0.z, a0.w, b1.z,
                                 b1.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c10[0], c10[1], c10[2], c10[3], c10[4],
                                 c10[5], c10[6], c10[7], a1.z, a1.w, b0.z,
                                 b0.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c11[0], c11[1], c11[2], c11[3], c11[4],
                                 c11[5], c11[6], c11[7], a1.z, a1.w, b1.z,
                                 b1.w);
    }
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int idx = tid + u * 256;
    const int slot = idx >> 7;
    const int h = (idx >> 3) & 15;
    const int c = (idx & 7) << 3;
    const int swz = c ^ ((h & 7) << 3);
    *reinterpret_cast<uint4*>(&s_u.qs[slot][h][swz]) = qn[u];
  }
  __syncthreads();
  if (wm < kHeadGroups) {
#pragma unroll
    for (int k = 0; k < 64; k += 8) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(
          &s_u.qs[slot0][q_row][k ^ q_swz]);
      const uint4 a1 = *reinterpret_cast<const uint4*>(
          &s_u.qs[slot1][q_row][k ^ q_swz]);
      const uint4 b0 =
          *reinterpret_cast<const uint4*>(&ks[b_row][64 + k]);
      const uint4 b1 =
          *reinterpret_cast<const uint4*>(&ks[b_row + 64][64 + k]);
      ONECAT_SM70_MMA_M8N8K4_F32(c00[0], c00[1], c00[2], c00[3], c00[4],
                                 c00[5], c00[6], c00[7], a0.x, a0.y, b0.x,
                                 b0.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c01[0], c01[1], c01[2], c01[3], c01[4],
                                 c01[5], c01[6], c01[7], a0.x, a0.y, b1.x,
                                 b1.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c10[0], c10[1], c10[2], c10[3], c10[4],
                                 c10[5], c10[6], c10[7], a1.x, a1.y, b0.x,
                                 b0.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c11[0], c11[1], c11[2], c11[3], c11[4],
                                 c11[5], c11[6], c11[7], a1.x, a1.y, b1.x,
                                 b1.y);
      ONECAT_SM70_MMA_M8N8K4_F32(c00[0], c00[1], c00[2], c00[3], c00[4],
                                 c00[5], c00[6], c00[7], a0.z, a0.w, b0.z,
                                 b0.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c01[0], c01[1], c01[2], c01[3], c01[4],
                                 c01[5], c01[6], c01[7], a0.z, a0.w, b1.z,
                                 b1.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c10[0], c10[1], c10[2], c10[3], c10[4],
                                 c10[5], c10[6], c10[7], a1.z, a1.w, b0.z,
                                 b0.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c11[0], c11[1], c11[2], c11[3], c11[4],
                                 c11[5], c11[6], c11[7], a1.z, a1.w, b1.z,
                                 b1.w);
    }
  }
  __syncthreads();

  auto reduce_half = [&](int slot, int col_off, float w0, float w2,
                         const float c[8]) {
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
    if ((lane & 17) == 0) {
      s_u.wscores[slot][wm][col_off + j0 + 0] = s0;
      s_u.wscores[slot][wm][col_off + j0 + 1] = s1;
      s_u.wscores[slot][wm][col_off + j0 + 4] = s4;
      s_u.wscores[slot][wm][col_off + j0 + 5] = s5;
    }
  };
  auto reduce_token = [&](int slot, int32_t tok_i, const float c_lo[8],
                          const float c_hi[8]) {
    float w0 = 0.0f, w2 = 0.0f;
    if (lane_has_w && tok_i < num_queries) {
      const float* hwr = hw + static_cast<size_t>(tok_i) * kH;
      w0 = __ldg(hwr + wm * 8 + row_a) * hw_scale;
      w2 = __ldg(hwr + wm * 8 + row_a + 2) * hw_scale;
    }
    reduce_half(slot, 0, w0, w2, c_lo);
    reduce_half(slot, 64, w0, w2, c_hi);
  };
  if (wm < kHeadGroups) {
    reduce_token(slot0, tok0, c00, c01);
    reduce_token(slot1, tok1, c10, c11);
  }
  __syncthreads();

  // 4 rows x 128 keys = 512 score elements; each of 256 threads writes two.
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int idx = tid + u * 256;
    const int slot = idx >> 7;
    const int j = idx & 127;
    const int64_t gp = col0 + j;
    const int32_t tok = tok_base + slot;
    if (gp < n_pools && tok < num_queries) {
      scores[static_cast<size_t>(tok) * n_pools + gp] =
          s_u.wscores[slot][0][j] + s_u.wscores[slot][1][j];
    }
  }
}
}  // namespace

extern "C" {

OnecatStatus onecat_hy41_indexer_pool_fp16(
    const OnecatHy41IndexerPoolDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_indexer_pool_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_groups < 0 || desc->pool_start_index < 0 ||
      desc->max_position <= 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_pool_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_groups == 0) return ONECAT_OK;
  if (desc->ik == nullptr || desc->w_value == nullptr ||
      desc->w_gate == nullptr || desc->intra_group_ape == nullptr ||
      desc->key_norm == nullptr || desc->cos_sin_cache == nullptr ||
      desc->pooled == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_pool_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t last_pos =
      static_cast<int64_t>(desc->pool_start_index + desc->num_groups) *
      kIdxKpool;
  if (last_pos > static_cast<int64_t>(desc->max_position)) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_pool_fp16: pool position exceeds max_position");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "indexer_pool");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  hy41_indexer_pool_kernel<<<desc->num_groups, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->ik), desc->w_value, desc->w_gate,
      desc->intra_group_ape, desc->key_norm, desc->cos_sin_cache,
      static_cast<half*>(desc->pooled), desc->num_groups,
      desc->pool_start_index, desc->eps);
  return check_kernel_launch("hy41_indexer_pool_kernel");
}

OnecatStatus onecat_hy41_indexer_score_accum_fp32(
    const OnecatHy41IndexerScoreDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_accum_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->head_index < 0 ||
      desc->head_index >= 16) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_accum_fp32: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) return ONECAT_OK;
  if (desc->tmp == nullptr || desc->hw == nullptr || desc->scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_accum_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "indexer_score_accum");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t total =
      static_cast<int64_t>(desc->m) * static_cast<int64_t>(desc->n);
  int64_t blocks = (total + 255) / 256;
  if (blocks > 65535) blocks = 65535;
  if (blocks < 1) blocks = 1;
  hy41_indexer_score_accum_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                                    cu_stream>>>(
      desc->tmp, desc->hw, desc->scores, total, desc->n, desc->head_index,
      desc->hw_scale);
  return check_kernel_launch("hy41_indexer_score_accum_kernel");
}

OnecatStatus onecat_hy41_indexer_score_fused_fp32(
    const OnecatHy41IndexerScoreFusedDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_fused_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_queries < 0 || desc->n_pools < 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_fused_fp32: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_queries == 0 || desc->n_pools == 0) return ONECAT_OK;
  if (desc->num_queries > 65535) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_fused_fp32: num_queries exceeds 65535");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->tmp == nullptr || desc->hw == nullptr ||
      desc->scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_fused_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "indexer_score_fused");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(
      static_cast<unsigned>((desc->n_pools + 255) / 256),
      static_cast<unsigned>(desc->num_queries), 1u);
  hy41_indexer_score_fused_kernel<<<grid, 256, 0, cu_stream>>>(
      desc->tmp, desc->hw, desc->scores, desc->num_queries, desc->n_pools,
      desc->hw_scale);
  return check_kernel_launch("hy41_indexer_score_fused_kernel");
}

OnecatStatus onecat_hy41_indexer_score_hmma_fp16(
    const OnecatHy41IndexerScoreHmmaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_hmma_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_queries < 0 || desc->n_pools < 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_hmma_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_queries == 0 || desc->n_pools == 0) return ONECAT_OK;
  if (desc->q == nullptr || desc->keys == nullptr || desc->hw == nullptr ||
      desc->scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_hmma_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (((reinterpret_cast<uintptr_t>(desc->q) |
        reinterpret_cast<uintptr_t>(desc->keys)) & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_score_hmma_fp16: q/keys must be 16B aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "indexer_score_hmma");
  }
  const dim3 grid(
      static_cast<unsigned>((desc->n_pools + 127) / 128),
      static_cast<unsigned>((desc->num_queries + 3) / 4), 1u);
  hy41_indexer_score_hmma_kernel<<<grid, 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q),
      static_cast<const half*>(desc->keys), desc->hw, desc->scores,
      desc->num_queries, desc->n_pools, desc->hw_scale);
  return check_kernel_launch("hy41_indexer_score_hmma_kernel");
}

OnecatStatus onecat_hy41_indexer_select_fp16(
    const OnecatHy41IndexerSelectDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_select_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_queries < 0 || desc->n_pools < 0 || desc->max_sel <= 0 ||
      desc->n_top_pool < 0 || desc->kpool <= 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_select_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_queries == 0) return ONECAT_OK;
  if (desc->scores == nullptr || desc->positions == nullptr ||
      desc->sel_idx == nullptr || desc->sel_count == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_select_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t words =
      (static_cast<int64_t>(desc->n_pools) + 31) / 32;
  if (words > 23552) {
    onecat::detail::set_last_error(
        "onecat_hy41_indexer_select_fp16: n_pools exceeds 96 KiB bitset");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t smem_bytes =
      (static_cast<size_t>(words > 0 ? words : 1)) * sizeof(uint32_t);
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "indexer_select");
  }
  if (smem_bytes > 48u * 1024u) {
    const cudaError_t attr_err = cudaFuncSetAttribute(
        hy41_indexer_select_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    if (attr_err != cudaSuccess) {
      return onecat::detail::check_cuda(attr_err, "indexer_select attr");
    }
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  hy41_indexer_select_kernel<<<desc->num_queries, kSelThreads, smem_bytes,
                               cu_stream>>>(
      desc->scores, desc->positions, desc->sel_idx, desc->sel_count,
      desc->num_queries, desc->n_pools, desc->max_sel, desc->n_top_pool,
      desc->kpool);
  return check_kernel_launch("hy41_indexer_select_kernel");
}

}  // extern "C"
