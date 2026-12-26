// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — High-throughput D=256 MLA Sink Attention Prefill kernel.
// 12 warps/CTA (3 warps/SMSP), BM=96 / BN=32, raw mma.sync.m8n8k4 (HMMA884)
// for both QK^T and PV, swizzled shared K/V (16 KiB each) and one-pass online
// softmax with FP32 m/l/O accumulation:
//   - Q[96,256] staged padded in smem; K = [k_nope 192, k_pe 64] swizzled;
//     V = kv_b[192:448] swizzled; both staged cooperatively per 32-key tile.
//   - Per warp: 8 query rows (two 8x8 row groups per lane via MmaTile8x32),
//     32 keys per tile; online softmax seeds m=sink/logit, l=1 so the learnable
//     sink participates in the denominator only (dropped from P*V).
//   - mask_mode 0: causal + optional sliding window; mask_mode 2: per-query
//     selection bitset (uint64 [T, bits_words], same workspace as the legacy
//     WMMA prefill kernel) with absolute k_pos_offset/k_end bounds.
//   - Row max/sum use 8-lane xor shuffles; P is written FP16 to warp-private
//     shared rows; O is rescaled in registers between tiles; epilogue
//     normalizes to FP16 in smem then writes coalesced with optional
//     sigmoid(gate_logits).
// Used via auto-dispatch for num_tokens >= 96; legacy kernel remains fallback.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "paged_attn_common.cuh"

#include "onecat/ops_attention_mla.h"

#include <atomic>
#include <mutex>

namespace {

using onecat::sm70::sigmoid_f32;

// Software-pipelined QK^T (8 x 32 x 256): overlaps next LDS.128/LDS.64 with
// current 24-cycle (3 warps/SMSP) HMMA884 using only 10 operand registers.
static __device__ __forceinline__ void qk_accumulate_d256_bm96(
    MmaTile8x32& s_tile, const __half* __restrict__ q_ptr,
    const __half* __restrict__ k_ptr, int32_t km) {
  uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + 0);
  uint2 kba = *reinterpret_cast<const uint2*>(k_ptr + ((0 ^ km) << 2));
#pragma unroll 1
  for (int32_t k_u4 = 0; k_u4 < 31; ++k_u4) {
    const int32_t dc4 = k_u4 << 1;
    const uint2 kbb = *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 1) ^ km) << 2));
    s_tile.mma_rc(qa.x, qa.y, kba.x, kba.y);
    const uint32_t qz = qa.z, qw = qa.w;
    qa = *reinterpret_cast<const uint4*>(q_ptr + ((k_u4 + 1) << 3));
    kba = *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 2) ^ km) << 2));
    s_tile.mma_rc(qz, qw, kbb.x, kbb.y);
  }
  const uint2 kbb = *reinterpret_cast<const uint2*>(k_ptr + ((63 ^ km) << 2));
  s_tile.mma_rc(qa.x, qa.y, kba.x, kba.y);
  s_tile.mma_rc(qa.z, qa.w, kbb.x, kbb.y);
}

// Software-pipelined PV (8 x 256 x 32): 2-MMA-ahead (48-cycle) rolling LDS.64
// window hides full SM70 SMEM latency while holding only 3 uint2 (6 regs) live.
static __device__ __forceinline__ void pv_accumulate_d256_bm96(
    FlashOAccum<256>& o_acc, const __half* __restrict__ p_row,
    const __half* __restrict__ s_v, int32_t lane) {
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  auto ld_v = [&](const __half* vp, int32_t vm, int32_t base_c4) -> uint2 {
    return *reinterpret_cast<const uint2*>(vp + (((base_c4 + pv_base_c4) ^ vm) << 2));
  };
  auto pv_step05 = [&](uint32_t p0, uint32_t p1, const __half* vp, int32_t vm,
                       uint2 vb0, uint2 vb1, uint2& vb6, uint2& vb7) {
    const uint2 vb2 = ld_v(vp, vm, 16); o_acc.t0.mma_rr(p0, p1, vb0.x, vb0.y);
    const uint2 vb3 = ld_v(vp, vm, 24); o_acc.t1.mma_rr(p0, p1, vb1.x, vb1.y);
    const uint2 vb4 = ld_v(vp, vm, 32); o_acc.t2.mma_rr(p0, p1, vb2.x, vb2.y);
    const uint2 vb5 = ld_v(vp, vm, 40); o_acc.t3.mma_rr(p0, p1, vb3.x, vb3.y);
    vb6 = ld_v(vp, vm, 48);             o_acc.t4.mma_rr(p0, p1, vb4.x, vb4.y);
    vb7 = ld_v(vp, vm, 56);             o_acc.t5.mma_rr(p0, p1, vb5.x, vb5.y);
  };

  uint4 pa = *reinterpret_cast<const uint4*>(p_row + 0);
  const __half* vp = s_v + (v_k_sub << 8);
  int32_t vm = swizzle_c4(v_k_sub, 0);
  uint2 vb0 = ld_v(vp, vm, 0), vb1 = ld_v(vp, vm, 8);

#pragma unroll 1
  for (int32_t kt = 0; kt < 32; kt += 8) {
    uint2 vb6, vb7;
    pv_step05(pa.x, pa.y, vp, vm, vb0, vb1, vb6, vb7);
    const int32_t v_row_b = kt + 4 + v_k_sub;
    vp = s_v + (v_row_b << 8);
    vm = swizzle_c4(v_row_b, 0);
    vb0 = ld_v(vp, vm, 0); o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
    vb1 = ld_v(vp, vm, 8); o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);

    const uint32_t pz = pa.z, pw = pa.w;
    pv_step05(pz, pw, vp, vm, vb0, vb1, vb6, vb7);
    if (kt < 24) {
      pa = *reinterpret_cast<const uint4*>(p_row + kt + 8);
      const int32_t v_row_n = kt + 8 + v_k_sub;
      vp = s_v + (v_row_n << 8);
      vm = swizzle_c4(v_row_n, 0);
      vb0 = ld_v(vp, vm, 0); o_acc.t6.mma_rr(pz, pw, vb6.x, vb6.y);
      vb1 = ld_v(vp, vm, 8); o_acc.t7.mma_rr(pz, pw, vb7.x, vb7.y);
    } else {
      o_acc.t6.mma_rr(pz, pw, vb6.x, vb6.y);
      o_acc.t7.mma_rr(pz, pw, vb7.x, vb7.y);
    }
  }
}



constexpr int32_t kQDim = 256;
constexpr int32_t kNope = 192;
constexpr int32_t kRope = 64;
constexpr int32_t kV = 256;
constexpr int32_t kKvB = kNope + kV;  // 448
constexpr int32_t kBM = 96;
constexpr int32_t kBN = 32;
constexpr int32_t kWarps = 12;
constexpr int32_t kThreads = kWarps * 32;  // 384
constexpr int32_t kQStride = 264;
constexpr int32_t kPStride = 40;

struct alignas(16) FastPrefillSmem {
  __half s_q[kBM][kQStride];   // 50,688 B
  __half s_k[kBN][kQDim];      // 16,384 B (swizzle_c4)
  __half s_v[kBN][kQDim];      // 16,384 B (swizzle_c4)
  __half s_p[kBM][kPStride];   //  7,680 B (warp-private P rows)
  int32_t s_rows;
  int32_t s_p_lo;
  int32_t s_p_hi;
  float s_sink;
  int32_t s_kpos[kBN];       // union-path current tile absolute key positions (-1 invalid)
  int32_t s_kn;              // union keys in current tile
  int32_t s_ucursor;         // union bitset bit cursor
  int32_t s_ucount;          // CTA union key count
  int32_t s_wred[kWarps];    // union-count warp reduction scratch
};
static_assert(sizeof(FastPrefillSmem) <= 98304u,
              "FastPrefillSmem exceeds 96 KiB SM70 SMEM");

__device__ __forceinline__ void fast_store_swizzled_u4(
    __half* __restrict__ buf, int32_t row, int32_t c8, const uint4& raw) {
  const int32_t m = swizzle_c4(row, 0);
  __half* dst = buf + (row << 8);
  const int32_t c4a = c8 << 1;
  *reinterpret_cast<uint2*>(dst + ((c4a ^ m) << 2)) =
      make_uint2(raw.x, raw.y);
  *reinterpret_cast<uint2*>(dst + (((c4a + 1) ^ m) << 2)) =
      make_uint2(raw.z, raw.w);
}

// `kSeg`: segmented DSA prefill mode. The same kernel computes attention over
// one key segment (`kv_b`/`k_pe` hold `kv_len` segment keys; `k_pos_offset` is
// the segment's absolute start; masks/selection bitsets remain absolute). It
// seeds the online-softmax state from the sink only when `inject_sink != 0`
// (otherwise m=-1e30,l=0), skips the gate epilogue, writes normalized ungated
// FP16 `out`, and stores raw per-(row,head) (m,l) into `seg_ml`. With
// `kSeg == false` the kernel is the original single-call prefill kernel.
template <bool kMask2, bool kSeg>
__global__ __launch_bounds__(kThreads, 1) void mla_sink_prefill_flash_v100_fast_kernel(
    const __half* __restrict__ q, const __half* __restrict__ kv_b,
    const __half* __restrict__ k_pe, const float* __restrict__ sink,
    const __half* __restrict__ gate, __half* __restrict__ out,
    const int32_t* __restrict__ q_positions,
    const uint64_t* __restrict__ sel_bits,
    uint64_t* __restrict__ union_bits, int32_t bits_words,
    int32_t mask_mode, int32_t num_tokens, int32_t num_heads,
    int32_t kv_len, int32_t k_pos_offset, int32_t window, float scale,
    float* __restrict__ seg_ml, int32_t inject_sink) {
  extern __shared__ __align__(16) unsigned char fast_smem_raw[];
  FastPrefillSmem& sm = *reinterpret_cast<FastPrefillSmem*>(fast_smem_raw);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  (void)mask_mode;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t head = static_cast<int32_t>(blockIdx.x);
  const int32_t qb = static_cast<int32_t>(gridDim.y) - 1 -
                     static_cast<int32_t>(blockIdx.y);
  const int32_t q0 = qb * kBM;
  const int32_t rows = min(kBM, num_tokens - q0);
  const int32_t k_end = k_pos_offset + kv_len - 1;

  // Stage Q[96,256] padded (rows beyond num_tokens zeroed); tid 0 computes the
  // CTA key range in parallel.
  for (int32_t idx = tid; idx < kBM * 32; idx += kThreads) {
    const int32_t r = idx >> 5;
    const int32_t c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < rows) {
      const __half* qr =
          q + (static_cast<size_t>(q0 + r) * num_heads + head) * kQDim;
      val = __ldg(reinterpret_cast<const uint4*>(qr + c8 * 8));
    }
    *reinterpret_cast<uint4*>(&sm.s_q[r][c8 * 8]) = val;
  }
  if (tid == 0) {
    int32_t qmin = 0x7fffffff;
    int32_t qmax = -1;
    for (int32_t r = 0; r < rows; ++r) {
      const int32_t qp =
          (q_positions != nullptr)
              ? __ldg(q_positions + q0 + r)
              : (k_pos_offset + kv_len - num_tokens + (q0 + r));
      if (qp < qmin) qmin = qp;
      if (qp > qmax) qmax = qp;
    }
    int32_t p_lo = k_pos_offset;
    if constexpr (!kMask2) {
      if (window > 0) {
        const int32_t wlo = qmin - window + 1;
        if (wlo > p_lo) p_lo = wlo;
      }
    }
    if (p_lo < 0) p_lo = 0;
    sm.s_rows = rows;
    sm.s_p_lo = p_lo;
    sm.s_p_hi = min(k_end, qmax);
    sm.s_sink = (sink != nullptr) ? __ldg(sink + head) : 0.0f;
  }
  __syncthreads();

  const int32_t p_lo = sm.s_p_lo;
  const int32_t p_hi = sm.s_p_hi;
  const float sink_v = sm.s_sink;

  // ---- mask_mode2 compact union path prologue ----
  uint64_t* ubits = nullptr;
  bool um = false;
  if constexpr (kMask2) {
    if (union_bits != nullptr && p_lo <= p_hi) {
      ubits = union_bits +
              static_cast<size_t>(qb * num_heads + head) * bits_words;
      int32_t lcount = 0;
      for (int32_t w = tid; w < bits_words; w += kThreads) {
        uint64_t acc = 0ULL;
        const uint64_t* rbp =
            sel_bits + static_cast<size_t>(q0) * bits_words + w;
        for (int32_t r = 0; r < rows; ++r)
          acc |= __ldg(rbp + static_cast<size_t>(r) * bits_words);
        const int32_t wb = w << 6;
        uint64_t m = ~0ULL;
        if (wb < p_lo) {
          const int32_t sh = p_lo - wb;
          m &= (sh >= 64) ? 0ULL : (~0ULL << sh);
        }
        if (wb + 63 > p_hi) {
          const int32_t sh = wb + 63 - p_hi;
          m &= (sh >= 64) ? 0ULL : (~0ULL >> sh);
        }
        acc &= m;
        ubits[w] = acc;
        lcount += __popcll(acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        lcount += __shfl_xor_sync(0xffffffffu, lcount, off);
      if (lane == 0) sm.s_wred[warp] = lcount;
      __syncthreads();
      if (tid == 0) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += sm.s_wred[w];
        sm.s_ucount = tot;
        sm.s_ucursor = 0;
        sm.s_kn = 0;
      }
      __syncthreads();
      const int32_t ucnt = sm.s_ucount;
      const int32_t range = p_hi - p_lo + 1;
      // Compact path only when the union is at most half the dense key range.
      if (ucnt == 0 || ucnt * 2 <= range) um = true;
    }
  }
  auto extract_next_union = [&]() {
    int32_t got = 0;
    int32_t b = sm.s_ucursor;
    const int32_t nbits = bits_words << 6;
    while (got < kBN && b < nbits) {
      const int32_t w = b >> 6;
      const uint64_t word = ubits[w] & (~0ULL << (b & 63));
      if (word == 0ULL) {
        b = (w + 1) << 6;
        continue;
      }
      const int32_t bo = __ffsll(static_cast<long long>(word)) - 1;
      b = (w << 6) + bo;
      sm.s_kpos[got++] = b;
      ++b;
    }
    for (int32_t i = got; i < kBN; ++i) sm.s_kpos[i] = -1;
    sm.s_kn = got;
    sm.s_ucursor = b;
  };

  // Lane <-> MmaTile8x32 mapping (same as Flash-V100 raw HMMA prefill).
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = warp * 8 + in_quad;
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const bool row_ok_e = r_e < rows;
  const bool row_ok_o = r_o < rows;
  const int32_t qpos_e =
      (q_positions != nullptr)
          ? (row_ok_e ? __ldg(q_positions + q0 + r_e) : 0)
          : (k_pos_offset + kv_len - num_tokens + (q0 + r_e));
  const int32_t qpos_o =
      (q_positions != nullptr)
          ? (row_ok_o ? __ldg(q_positions + q0 + r_o) : 0)
          : (k_pos_offset + kv_len - num_tokens + (q0 + r_o));
  const uint64_t* rowbits_e =
      (row_ok_e && kMask2 && sel_bits != nullptr)
          ? (sel_bits + static_cast<size_t>(q0 + r_e) * bits_words)
          : nullptr;
  const uint64_t* rowbits_o =
      (row_ok_o && kMask2 && sel_bits != nullptr)
          ? (sel_bits + static_cast<size_t>(q0 + r_o) * bits_words)
          : nullptr;

  // Row-constant allowed interval: invalid rows get hi=-1 (always false).
  const int32_t lo0 = max(k_pos_offset, 0);
  const int32_t hi_e = row_ok_e ? min(k_end, qpos_e) : -1;
  const int32_t hi_o = row_ok_o ? min(k_end, qpos_o) : -1;
  const int32_t lo_e =
      row_ok_e ? ((!kMask2 && window > 0) ? max(lo0, qpos_e - window + 1) : lo0)
               : 0;
  const int32_t lo_o =
      row_ok_o ? ((!kMask2 && window > 0) ? max(lo0, qpos_o - window + 1) : lo0)
               : 0;

  auto stage_tile = [&](int32_t base_abs, int32_t use_union) {
    const int32_t key0 = tid >> 5;
    const int32_t c8 = tid & 31;
    const bool hasC = tid < 256;
    auto slot_of_key = [&](int32_t key) -> int32_t {
      const int32_t p = (use_union != 0) ? sm.s_kpos[key] : (base_abs + key);
      return (p >= 0) ? (p - k_pos_offset) : -1;
    };
    const int32_t slotA = slot_of_key(key0);
    const int32_t slotB = slot_of_key(key0 + 12);
    const int32_t slotC = hasC ? slot_of_key(key0 + 24) : -1;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    uint4 kA = z, vA = z, kB = z, vB = z, kC = z, vC = z;
    auto load_one = [&](int32_t slot, uint4& kr, uint4& vr) {
      if (slot >= 0 && slot < kv_len) {
        const __half* krow =
            kv_b + (static_cast<size_t>(slot) * num_heads + head) * kKvB;
        vr = __ldg(reinterpret_cast<const uint4*>(krow + kNope + c8 * 8));
        if (c8 < 24) {
          kr = __ldg(reinterpret_cast<const uint4*>(krow + c8 * 8));
        } else {
          kr = __ldg(reinterpret_cast<const uint4*>(
              k_pe + static_cast<size_t>(slot) * kRope + (c8 - 24) * 8));
        }
      }
    };
    load_one(slotA, kA, vA);
    load_one(slotB, kB, vB);
    if (hasC) load_one(slotC, kC, vC);
    fast_store_swizzled_u4(&sm.s_k[0][0], key0, c8, kA);
    fast_store_swizzled_u4(&sm.s_v[0][0], key0, c8, vA);
    fast_store_swizzled_u4(&sm.s_k[0][0], key0 + 12, c8, kB);
    fast_store_swizzled_u4(&sm.s_v[0][0], key0 + 12, c8, vB);
    if (hasC) {
      fast_store_swizzled_u4(&sm.s_k[0][0], key0 + 24, c8, kC);
      fast_store_swizzled_u4(&sm.s_v[0][0], key0 + 24, c8, vC);
    }
  };

  FlashOAccum<256> o_acc;
  o_acc.zero();
  float sm_scaled_e = 1.0f, sm_scaled_o = 1.0f;
  float m_e, m_o, l_e, l_o;
  if constexpr (kSeg) {
    if (inject_sink != 0) {
      m_e = sink_v;
      m_o = sink_v;
      l_e = 1.0f;
      l_o = 1.0f;
    } else {
      // No sink on continuation segments: empty/no-selected segment state must
      // stay well defined (m=-1e30,l=0; the combine op treats l<=0 as empty).
      m_e = -1e30f;
      m_o = -1e30f;
      l_e = 0.0f;
      l_o = 0.0f;
    }
  } else {
    m_e = sink_v;
    m_o = sink_v;
    l_e = 1.0f;
    l_o = 1.0f;
  }

  if (p_lo <= p_hi) {
    for (int32_t tile_idx = 0;; ++tile_idx) {
      int32_t base = p_lo;
      if constexpr (kMask2) {
        if (um) {
          if (tid == 0) extract_next_union();
          __syncthreads();
          if (sm.s_kn == 0) break;
        }
      }
      if (!um) {
        base = p_lo + tile_idx * kBN;
        if (base > p_hi) break;
      }
      stage_tile(base, um ? 1 : 0);
      __syncthreads();
      MmaTile8x32 s_tile;
      s_tile.zero();
      qk_accumulate_d256_bm96(s_tile, &sm.s_q[q_row_smem][0],
                              &sm.s_k[k_row][0], swizzle_c4(k_row, 0));

      sm_scaled_e = 1.0f;
      sm_scaled_o = 1.0f;
      bool ok0_e, ok1_e, ok4_e, ok5_e, ok0_o, ok1_o, ok4_o, ok5_o;
      if constexpr (kMask2) {
        auto bit_e = [&](int32_t p) -> bool {
          if (p < lo0 || p > hi_e) return false;
          const uint64_t w = __ldg(rowbits_e + (p >> 6));
          return ((w >> (p & 63)) & 1ULL) != 0ULL;
        };
        auto bit_o = [&](int32_t p) -> bool {
          if (p < lo0 || p > hi_o) return false;
          const uint64_t w = __ldg(rowbits_o + (p >> 6));
          return ((w >> (p & 63)) & 1ULL) != 0ULL;
        };
        if (um) {
          const int32_t kp0 = sm.s_kpos[c0];
          const int32_t kp1 = sm.s_kpos[c0 + 1];
          const int32_t kp4 = sm.s_kpos[c0 + 4];
          const int32_t kp5 = sm.s_kpos[c0 + 5];
          ok0_e = bit_e(kp0);
          ok1_e = bit_e(kp1);
          ok4_e = bit_e(kp4);
          ok5_e = bit_e(kp5);
          ok0_o = bit_o(kp0);
          ok1_o = bit_o(kp1);
          ok4_o = bit_o(kp4);
          ok5_o = bit_o(kp5);
        } else {
          const int32_t p0 = base + c0;
          const int32_t p0v = p0;
          const int32_t w0 = base >> 6;
          const int32_t w1 = (base + kBN - 1) >> 6;
          uint64_t we0 = 0ULL, we1 = 0ULL, wo0 = 0ULL, wo1 = 0ULL;
          if (row_ok_e) {
            we0 = __ldg(rowbits_e + w0);
            if (w1 != w0 && w1 < bits_words) we1 = __ldg(rowbits_e + w1);
          }
          if (row_ok_o) {
            wo0 = __ldg(rowbits_o + w0);
            if (w1 != w0 && w1 < bits_words) wo1 = __ldg(rowbits_o + w1);
          }
          auto wbit_e = [&](int32_t p) -> bool {
            if (p < lo0 || p > hi_e) return false;
            const int32_t pw = p >> 6;
            const uint64_t w = (pw == w0) ? we0 : ((pw == w1) ? we1 : 0ULL);
            return ((w >> (p & 63)) & 1ULL) != 0ULL;
          };
          auto wbit_o = [&](int32_t p) -> bool {
            if (p < lo0 || p > hi_o) return false;
            const int32_t pw = p >> 6;
            const uint64_t w = (pw == w0) ? wo0 : ((pw == w1) ? wo1 : 0ULL);
            return ((w >> (p & 63)) & 1ULL) != 0ULL;
          };
          ok0_e = wbit_e(p0v + 0);
          ok1_e = wbit_e(p0v + 1);
          ok4_e = wbit_e(p0v + 4);
          ok5_e = wbit_e(p0v + 5);
          ok0_o = wbit_o(p0v + 0);
          ok1_o = wbit_o(p0v + 1);
          ok4_o = wbit_o(p0v + 4);
          ok5_o = wbit_o(p0v + 5);
        }
      } else {
        const int32_t p0 = base + c0;
        auto in_e = [&](int32_t p) -> bool {
          return row_ok_e && p >= lo_e && p <= hi_e;
        };
        auto in_o = [&](int32_t p) -> bool {
          return row_ok_o && p >= lo_o && p <= hi_o;
        };
        ok0_e = in_e(p0 + 0);
        ok1_e = in_e(p0 + 1);
        ok4_e = in_e(p0 + 4);
        ok5_e = in_e(p0 + 5);
        ok0_o = in_o(p0 + 0);
        ok1_o = in_o(p0 + 1);
        ok4_o = in_o(p0 + 4);
        ok5_o = in_o(p0 + 5);
      }
      {
        const float s0 = ok0_e ? s_tile.v0 * scale : -1e30f;
        const float s1 = ok1_e ? s_tile.v1 * scale : -1e30f;
        const float s4 = ok4_e ? s_tile.v4 * scale : -1e30f;
        const float s5 = ok5_e ? s_tile.v5 * scale : -1e30f;
        const float tile_max =
            row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
        const bool has = tile_max > -1e29f;
        const float m_new = has ? fmaxf(m_e, tile_max) : m_e;
        const float alpha =
            has ? ((m_new > m_e) ? expf(m_e - m_new) : 1.0f) : 1.0f;
        const float pv0 = (has && ok0_e) ? expf(s0 - m_new) : 0.0f;
        const float pv1 = (has && ok1_e) ? expf(s1 - m_new) : 0.0f;
        const float pv4 = (has && ok4_e) ? expf(s4 - m_new) : 0.0f;
        const float pv5 = (has && ok5_e) ? expf(s5 - m_new) : 0.0f;
        const float tl = row_reduce_sum_8((pv0 + pv1) + (pv4 + pv5));
        if (has) {
          l_e = fmaf(l_e, alpha, tl);
          m_e = m_new;
        }
        *reinterpret_cast<half2*>(&sm.s_p[r_e][c0]) =
            __floats2half2_rn(pv0, pv1);
        *reinterpret_cast<half2*>(&sm.s_p[r_e][c0 + 4]) =
            __floats2half2_rn(pv4, pv5);
        sm_scaled_e = alpha;
      }
      {
        const float s0 = ok0_o ? s_tile.v2 * scale : -1e30f;
        const float s1 = ok1_o ? s_tile.v3 * scale : -1e30f;
        const float s4 = ok4_o ? s_tile.v6 * scale : -1e30f;
        const float s5 = ok5_o ? s_tile.v7 * scale : -1e30f;
        const float tile_max =
            row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
        const bool has = tile_max > -1e29f;
        const float m_new = has ? fmaxf(m_o, tile_max) : m_o;
        const float alpha =
            has ? ((m_new > m_o) ? expf(m_o - m_new) : 1.0f) : 1.0f;
        const float pv0 = (has && ok0_o) ? expf(s0 - m_new) : 0.0f;
        const float pv1 = (has && ok1_o) ? expf(s1 - m_new) : 0.0f;
        const float pv4 = (has && ok4_o) ? expf(s4 - m_new) : 0.0f;
        const float pv5 = (has && ok5_o) ? expf(s5 - m_new) : 0.0f;
        const float tl = row_reduce_sum_8((pv0 + pv1) + (pv4 + pv5));
        if (has) {
          l_o = fmaf(l_o, alpha, tl);
          m_o = m_new;
        }
        *reinterpret_cast<half2*>(&sm.s_p[r_o][c0]) =
            __floats2half2_rn(pv0, pv1);
        *reinterpret_cast<half2*>(&sm.s_p[r_o][c0 + 4]) =
            __floats2half2_rn(pv4, pv5);
        sm_scaled_o = alpha;
      }
      if (sm_scaled_e != 1.0f || sm_scaled_o != 1.0f) {
        o_acc.scale_rows(sm_scaled_e, sm_scaled_o);
      }
      __syncwarp();
      pv_accumulate_d256_bm96(o_acc, &sm.s_p[q_row_smem][0], &sm.s_v[0][0],
                              lane);
      __syncthreads();
    }
  }

  // Epilogue: normalize FP32 O.
  const float inv_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
  if constexpr (kSeg) {
    // Segmented mode: write normalized FP32 output directly from registers
    // (no gate; gate is applied once in the finalize op) and the raw (m,l)
    // online-softmax state. Callers pass a F32 buffer in `out`.
    const size_t row_stride = static_cast<size_t>(num_heads) * kQDim;
    const int32_t re = row_ok_e ? r_e : 0;
    const int32_t ro = row_ok_o ? r_o : 0;
    float* oe = reinterpret_cast<float*>(out) +
                (static_cast<size_t>(q0 + re) * num_heads + head) * kQDim;
    float* oo = reinterpret_cast<float*>(out) +
                (static_cast<size_t>(q0 + ro) * num_heads + head) * kQDim;
    (void)row_stride;
    o_acc.t0.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 0 + c0, inv_e,
                               inv_o);
    o_acc.t1.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 32 + c0, inv_e,
                               inv_o);
    o_acc.t2.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 64 + c0, inv_e,
                               inv_o);
    o_acc.t3.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 96 + c0, inv_e,
                               inv_o);
    o_acc.t4.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 128 + c0, inv_e,
                               inv_o);
    o_acc.t5.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 160 + c0, inv_e,
                               inv_o);
    o_acc.t6.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 192 + c0, inv_e,
                               inv_o);
    o_acc.t7.store_fp32_global(oe, oo, row_ok_e, row_ok_o, 224 + c0, inv_e,
                               inv_o);
    // One lane per row group writes the raw softmax state: lanes with bits
    // 1..3 clear hold the row-reduced m/l (row_reduce_8 XORs mod 2/4/8).
    if ((lane & 14) == 0) {
      if (row_ok_e) {
        const size_t mli =
            (static_cast<size_t>(q0 + r_e) * num_heads + head) * 2;
        *reinterpret_cast<float2*>(seg_ml + mli) = make_float2(m_e, l_e);
      }
      if (row_ok_o) {
        const size_t mli =
            (static_cast<size_t>(q0 + r_o) * num_heads + head) * 2;
        *reinterpret_cast<float2*>(seg_ml + mli) = make_float2(m_o, l_o);
      }
    }
  } else {
    // Single-call prefill: normalize FP32 O into dead s_q rows, sync, then
    // coalesced uint4 stores with optional FP32-sigmoid gate.
    o_acc.t0.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 0 + c0, inv_e,
                             inv_o);
    o_acc.t1.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 32 + c0, inv_e,
                             inv_o);
    o_acc.t2.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 64 + c0, inv_e,
                             inv_o);
    o_acc.t3.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 96 + c0, inv_e,
                             inv_o);
    o_acc.t4.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 128 + c0, inv_e,
                             inv_o);
    o_acc.t5.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 160 + c0, inv_e,
                             inv_o);
    o_acc.t6.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 192 + c0, inv_e,
                             inv_o);
    o_acc.t7.store_half_smem(&sm.s_q[0][0], kQStride, r_e, r_o, 224 + c0, inv_e,
                             inv_o);
    __syncthreads();
    for (int32_t idx = tid; idx < rows * 32; idx += kThreads) {
      const int32_t r = idx >> 5;
      const int32_t c8 = idx & 31;
      const size_t off =
          (static_cast<size_t>(q0 + r) * num_heads + head) * kQDim + c8 * 8;
      uint4 ov = *reinterpret_cast<const uint4*>(&sm.s_q[r][c8 * 8]);
      if (gate != nullptr) {
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + off));
        const __half* gh = reinterpret_cast<const __half*>(&gv);
        __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          oh[i] = __float2half_rn(__half2float(oh[i]) *
                                  sigmoid_f32(__half2float(gh[i])));
        }
      }
      *reinterpret_cast<uint4*>(out + off) = ov;
    }
  }
}

std::atomic<uint32_t> g_fast_attr_mask{0u};
std::mutex g_fast_attr_mutex;

bool ensure_fast_attr(int dev) {
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit != 0u && (g_fast_attr_mask.load(std::memory_order_acquire) & bit)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(g_fast_attr_mutex);
  if (bit != 0u && (g_fast_attr_mask.load(std::memory_order_relaxed) & bit)) {
    return true;
  }
  cudaError_t err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<true, false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(FastPrefillSmem)));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<false, false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(FastPrefillSmem)));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<true, true>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(FastPrefillSmem)));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<false, true>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(FastPrefillSmem)));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<true, false>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<false, false>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<true, true>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  err = cudaFuncSetAttribute(
      mla_sink_prefill_flash_v100_fast_kernel<false, true>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (bit != 0u) g_fast_attr_mask.fetch_or(bit, std::memory_order_release);
  return true;
}

}  // namespace

bool hy41_mla_sink_attn_prefill_fast_launch(
    const OnecatMlaSinkAttnPrefillDesc* desc, const uint64_t* sel_bits,
    int32_t bits_words, cudaStream_t cu_stream, int dev) {
  if (!ensure_fast_attr(dev)) return false;
  const int32_t qblocks = (desc->num_tokens + kBM - 1) / kBM;
  const dim3 grid(static_cast<unsigned>(desc->num_heads),
                  static_cast<unsigned>(qblocks), 1u);
  uint64_t* union_bits = nullptr;
  if (desc->mask_mode == 2 && desc->workspace != nullptr) {
    const uint64_t row_bytes =
        static_cast<uint64_t>(desc->num_tokens) *
        static_cast<uint64_t>(bits_words) * 8u;
    const uint64_t extra =
        static_cast<uint64_t>(desc->num_heads) *
        static_cast<uint64_t>(qblocks) * static_cast<uint64_t>(bits_words) *
        8u;
    if (desc->workspace_bytes >= row_bytes + extra) {
      union_bits = reinterpret_cast<uint64_t*>(
          reinterpret_cast<uint8_t*>(desc->workspace) + row_bytes);
    }
  }
  if (desc->mask_mode == 2) {
    mla_sink_prefill_flash_v100_fast_kernel<true, false>
        <<<grid, kThreads, sizeof(FastPrefillSmem), cu_stream>>>(
            static_cast<const __half*>(desc->q),
            static_cast<const __half*>(desc->kv_b),
            static_cast<const __half*>(desc->k_pe), desc->sink,
            static_cast<const __half*>(desc->gate_logits),
            static_cast<__half*>(desc->out), desc->q_positions, sel_bits,
            union_bits, bits_words, desc->mask_mode, desc->num_tokens,
            desc->num_heads,
            desc->kv_len, desc->k_pos_offset, desc->window, desc->scale,
            nullptr, 0);
  } else {
    mla_sink_prefill_flash_v100_fast_kernel<false, false>
        <<<grid, kThreads, sizeof(FastPrefillSmem), cu_stream>>>(
            static_cast<const __half*>(desc->q),
            static_cast<const __half*>(desc->kv_b),
            static_cast<const __half*>(desc->k_pe), desc->sink,
            static_cast<const __half*>(desc->gate_logits),
            static_cast<__half*>(desc->out), desc->q_positions, sel_bits,
            union_bits, bits_words, desc->mask_mode, desc->num_tokens,
            desc->num_heads,
            desc->kv_len, desc->k_pos_offset, desc->window, desc->scale,
            nullptr, 0);
  }
  return true;
}

// Segmented DSA prefill launcher: same grid/workspace/union-bitset contract as
// the single-call fast launcher, but keys are one segment [k_pos_offset,
// k_pos_offset+kv_len); gate is skipped; seg_ml receives raw (m,l) pairs.
bool hy41_mla_sink_attn_prefill_seg_fast_launch(
    const OnecatHy41MlaPrefillSegDesc* desc, const uint64_t* sel_bits,
    int32_t bits_words, cudaStream_t cu_stream, int dev) {
  if (!ensure_fast_attr(dev)) return false;
  const int32_t qblocks = (desc->num_tokens + kBM - 1) / kBM;
  const dim3 grid(static_cast<unsigned>(desc->num_heads),
                  static_cast<unsigned>(qblocks), 1u);
  uint64_t* union_bits = nullptr;
  if (desc->mask_mode == 2 && desc->workspace != nullptr) {
    const uint64_t row_bytes =
        static_cast<uint64_t>(desc->num_tokens) *
        static_cast<uint64_t>(bits_words) * 8u;
    const uint64_t extra =
        static_cast<uint64_t>(desc->num_heads) *
        static_cast<uint64_t>(qblocks) * static_cast<uint64_t>(bits_words) *
        8u;
    if (desc->workspace_bytes >= row_bytes + extra) {
      union_bits = reinterpret_cast<uint64_t*>(
          reinterpret_cast<uint8_t*>(desc->workspace) + row_bytes);
    }
  }
  if (desc->mask_mode == 2) {
    mla_sink_prefill_flash_v100_fast_kernel<true, true>
        <<<grid, kThreads, sizeof(FastPrefillSmem), cu_stream>>>(
            static_cast<const __half*>(desc->q),
            static_cast<const __half*>(desc->kv_b),
            static_cast<const __half*>(desc->k_pe), desc->sink,
            nullptr, static_cast<__half*>(desc->out), desc->q_positions,
            sel_bits, union_bits, bits_words, desc->mask_mode,
            desc->num_tokens, desc->num_heads, desc->kv_len,
            desc->k_pos_offset, desc->window, desc->scale, desc->seg_ml,
            desc->inject_sink);
  } else {
    mla_sink_prefill_flash_v100_fast_kernel<false, true>
        <<<grid, kThreads, sizeof(FastPrefillSmem), cu_stream>>>(
            static_cast<const __half*>(desc->q),
            static_cast<const __half*>(desc->kv_b),
            static_cast<const __half*>(desc->k_pe), desc->sink,
            nullptr, static_cast<__half*>(desc->out), desc->q_positions,
            sel_bits, union_bits, bits_words, desc->mask_mode,
            desc->num_tokens, desc->num_heads, desc->kv_len,
            desc->k_pos_offset, desc->window, desc->scale, desc->seg_ml,
            desc->inject_sink);
  }
  return true;
}
