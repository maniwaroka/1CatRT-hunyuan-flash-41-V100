// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Native Hy4.1-flash HQ8-32M dense projection kernels (SM70):
//   onecat_hq8_gemm_fp16: y = x @ W_hq8^T (+ bias)
//
// Weight encoding (identical bytes to `dense.hq8` / HQ8PACK1):
//   codes  [n, k] INT8 row-major,   k % 32 == 0
//   scales [n, k/32] FP16 row-major, per-32-block
// Row r decodes to W = WHT32(codes[r, 32b..32b+32] * scales[r, b]) per block, where
// WHT32 is the normalized 32-point Walsh-Hadamard transform (5 butterfly stages then
// 1/sqrt(32)). WHT32 is symmetric and orthogonal, so
//   y = W · x = sum_b (codes_b * scale_b) · WHT32(x_b).
// Paths:
//   - M == 1 (k <= 4096): single fused launch. Each CTA stages the FP32 WHT-32 of x in
//     shared memory once, then its 8 warps compute 8 output rows reading each code word
//     once. No FP16 rounding of xr or q*scale; error is only the FP32 reduction order.
//   - M == 2..8: one FP32 WHT-32 activation kernel into `workspace` + warp-per-row GEMV
//     reading the codes once for all tokens.
//   - M > 8: FP16 WHT-32 activation kernel + 64x128x32 tiled HMMA (m8n8k4, four quad-pairs
//     as four 8-row output groups), double-buffered K-tiles (prefetch next tile into
//     registers while computing the current one), M-tile-inner grid order for L2 weight
//     reuse, and optional split-K (partial FP32 planes in `workspace` + reduce kernel)
//     for low-CTA shapes. Weight tiles are dequantized on the fly into shared memory with
//     the conflict-free XOR swizzle of the FP16 dense engine.
//   - M >= 128 (prefill): dequantize the weight shard once to an FP16 row-major matrix in
//     `workspace` (one warp per 32-code block, bit-identical to the packer's inverse-WHT
//     F16 path) and call the shared cuBLASLt FP16 dense op `onecat_gemm_fp16` (FP32
//     accumulation, bias / FP32 output). Falls back to the HMMA path when the workspace
//     cannot hold the FP16 shard (e.g. replicated lm_head) or operands are unaligned.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#include "kernels/common/core_common.cuh"
#include "kernels/gemm/dense_tc_mma_sm70.cuh"
#include "onecat/ops_gemm.h"

namespace {

using onecat::sm70::MmaAcc8;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

constexpr int kHq8Block = 32;
/// `1 / sqrt(32)` rounded to float32 (`0x3e3504f3`), matching `hq8_convert.py` / packer.
constexpr float kInvSqrt32 = 0.17677669529663687f;
/// Largest K fused into the M=1 shared-memory GEMV (FP32 xr = 16 KiB shared).
constexpr int kFusedMaxK = 4096;
/// Minimum M for the dequant-to-FP16 + cuBLASLt hybrid prefill path.
constexpr int kHybridMinM = 128;

// ============================================================================
// WHT-32 activation transform (one warp per 32-element block, all blocks parallel)
// ============================================================================

/// In-place normalized WHT-32 of the 32 lanes of a warp (lane j holds x[j]).
/// Exactly the 5-stage butterfly order of the packer dequantizer:
/// for bit = 1,2,4,8,16: (lo, hi) -> (lo + hi, lo - hi), then * 1/sqrt(32).
__device__ __forceinline__ float hq8_wht32_lane(float v, int lane) {
  float x = v;
#pragma unroll
  for (int bit = 1; bit < 32; bit <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, x, bit);
    x = (lane & bit) ? (other - x) : (x + other);
  }
  return x * kInvSqrt32;
}

/// FP16 output variant (used by the HMMA prefill path): xr[m, k] in FP16.
__global__ __launch_bounds__(256, 4) void hq8_wht32_f16_kernel(
    const half* __restrict__ input, half* __restrict__ out, int m, int k) {
  const int nb = k >> 5;
  const int gid =
      static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int lane = gid & 31;
  const int wid = gid >> 5;
  if (wid >= m * nb) return;
  const int row = wid / nb;
  const int b = wid - row * nb;
  const size_t off =
      static_cast<size_t>(row) * k + static_cast<size_t>(b << 5) + lane;
  const float v = __half2float(__ldg(input + off));
  out[off] = __float2half_rn(hq8_wht32_lane(v, lane));
}

/// FP32 output variant (used by the M=2..8 GEMV path): xr[m, k] in FP32.
__global__ __launch_bounds__(256, 4) void hq8_wht32_f32_kernel(
    const half* __restrict__ input, float* __restrict__ out, int m, int k) {
  const int nb = k >> 5;
  const int gid =
      static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int lane = gid & 31;
  const int wid = gid >> 5;
  if (wid >= m * nb) return;
  const int row = wid / nb;
  const int b = wid - row * nb;
  const size_t off =
      static_cast<size_t>(row) * k + static_cast<size_t>(b << 5) + lane;
  const float v = __half2float(__ldg(input + off));
  out[off] = hq8_wht32_lane(v, lane);
}

/// Dequantizes a whole HQ8-32M weight shard to a row-major FP16 matrix [n, k] using the
/// exact inverse-WHT F16 reference order (v = q*d in f32, 5-stage WHT-32, *1/sqrt(32),
/// round-to-nearest FP16), one warp per 32-code block. Used by the large-M hybrid path.
__global__ __launch_bounds__(256, 4) void hq8_dequant_wht32_f16_kernel(
    const signed char* __restrict__ codes, const half* __restrict__ scales,
    half* __restrict__ w, int n, int k) {
  const int nb = k >> 5;
  const size_t total_warps = static_cast<size_t>(n) * static_cast<size_t>(nb);
  const size_t wid =
      (static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x) >> 5;
  if (wid >= total_warps) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(wid / static_cast<size_t>(nb));
  const int b = static_cast<int>(wid - static_cast<size_t>(row) * nb);
  const size_t off =
      static_cast<size_t>(row) * k + (static_cast<size_t>(b) << 5) + lane;
  const float d =
      __half2float(__ldg(scales + static_cast<size_t>(row) * nb + b));
  const float q = static_cast<float>(static_cast<signed char>(codes[off]));
  w[off] = __float2half_rn(hq8_wht32_lane(q * d, lane));
}

// ============================================================================
// M == 1 fused WHT + GEMV: one launch, FP32 xr staged in shared memory
// ============================================================================

template <bool OutFp32>
__global__ __launch_bounds__(256, 4) void hq8_gemv_m1_fused_kernel(
    const half* __restrict__ x, const signed char* __restrict__ codes,
    const half* __restrict__ scales, const half* __restrict__ bias,
    void* __restrict__ output, int n, int k) {
  __shared__ float s_xr[kFusedMaxK];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = k >> 5;
  const half* xrow = x;

  // Stage the full FP32 WHT-32 of x into shared memory (8 warps split the blocks).
  // 4 blocks in flight per warp to cover the global-load latency on this critical path.
  int b = warp;
  for (; b + 24 < nb; b += 32) {
    const float v0 = __half2float(__ldg(xrow + (b << 5) + lane));
    const float v1 = __half2float(__ldg(xrow + ((b + 8) << 5) + lane));
    const float v2 = __half2float(__ldg(xrow + ((b + 16) << 5) + lane));
    const float v3 = __half2float(__ldg(xrow + ((b + 24) << 5) + lane));
    s_xr[(b << 5) + lane] = hq8_wht32_lane(v0, lane);
    s_xr[((b + 8) << 5) + lane] = hq8_wht32_lane(v1, lane);
    s_xr[((b + 16) << 5) + lane] = hq8_wht32_lane(v2, lane);
    s_xr[((b + 24) << 5) + lane] = hq8_wht32_lane(v3, lane);
  }
  for (; b < nb; b += 8) {
    const int off = (b << 5) + lane;
    const float v = __half2float(__ldg(xrow + off));
    s_xr[off] = hq8_wht32_lane(v, lane);
  }
  __syncthreads();

  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= n) return;
  const int s_nb = k >> 5;
  const signed char* crow = codes + static_cast<size_t>(row) * k;
  const half* srow = scales + static_cast<size_t>(row) * s_nb;

  float acc = 0.0f;
  int base = 0;
  for (; base + 128 <= k; base += 128) {
    const int off = base + (lane << 2);
    const uint32_t q4 =
        __ldg(reinterpret_cast<const uint32_t*>(crow + off));
    const float d = __half2float(__ldg(srow + (off >> 5)));
    const float4 xv = *reinterpret_cast<const float4*>(&s_xr[off]);
    const float q0 = static_cast<float>(static_cast<signed char>(q4 & 0xffu));
    const float q1 =
        static_cast<float>(static_cast<signed char>((q4 >> 8) & 0xffu));
    const float q2 =
        static_cast<float>(static_cast<signed char>((q4 >> 16) & 0xffu));
    const float q3 =
        static_cast<float>(static_cast<signed char>((q4 >> 24) & 0xffu));
    acc = fmaf(d, q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w, acc);
  }
  for (; base < k; base += 128) {
    const int off = base + (lane << 2);
    if (off < k) {
      const uint32_t q4 =
          __ldg(reinterpret_cast<const uint32_t*>(crow + off));
      const float d = __half2float(__ldg(srow + (off >> 5)));
      const float4 xv = *reinterpret_cast<const float4*>(&s_xr[off]);
      const float q0 = static_cast<float>(static_cast<signed char>(q4 & 0xffu));
      const float q1 =
          static_cast<float>(static_cast<signed char>((q4 >> 8) & 0xffu));
      const float q2 =
          static_cast<float>(static_cast<signed char>((q4 >> 16) & 0xffu));
      const float q3 =
          static_cast<float>(static_cast<signed char>((q4 >> 24) & 0xffu));
      acc = fmaf(d, q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    if (bias != nullptr) acc += __half2float(__ldg(bias + row));
    if constexpr (OutFp32) {
      static_cast<float*>(output)[row] = acc;
    } else {
      static_cast<half*>(output)[row] = __float2half_rn(acc);
    }
  }
}

// ============================================================================
// M = 2..8 (and M=1 K>4096 fallback) GEMV: warp-per-row, FP32 xr from workspace
// ============================================================================

template <int MaxM, bool OutFp32>
__global__ __launch_bounds__(128, 4) void hq8_gemv_kernel(
    const float* __restrict__ xr, const signed char* __restrict__ codes,
    const half* __restrict__ scales, const half* __restrict__ bias,
    void* __restrict__ output, int m, int n, int k) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= n) return;

  const int nb = k >> 5;
  const signed char* crow = codes + static_cast<size_t>(row) * k;
  const half* srow = scales + static_cast<size_t>(row) * nb;

  float acc[MaxM];
#pragma unroll
  for (int t = 0; t < MaxM; ++t) acc[t] = 0.0f;

  int base = 0;
  for (; base + 128 <= k; base += 128) {
    const int off = base + (lane << 2);
    const uint32_t q4 =
        __ldg(reinterpret_cast<const uint32_t*>(crow + off));
    const float d = __half2float(__ldg(srow + (off >> 5)));
    const float q0 = static_cast<float>(static_cast<signed char>(q4 & 0xffu));
    const float q1 =
        static_cast<float>(static_cast<signed char>((q4 >> 8) & 0xffu));
    const float q2 =
        static_cast<float>(static_cast<signed char>((q4 >> 16) & 0xffu));
    const float q3 =
        static_cast<float>(static_cast<signed char>((q4 >> 24) & 0xffu));
#pragma unroll
    for (int t = 0; t < MaxM; ++t) {
      if (t < m) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            xr + static_cast<size_t>(t) * k + off));
        acc[t] = fmaf(d, q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w,
                      acc[t]);
      }
    }
  }
  for (; base < k; base += 128) {
    const int off = base + (lane << 2);
    if (off < k) {
      const uint32_t q4 =
          __ldg(reinterpret_cast<const uint32_t*>(crow + off));
      const float d = __half2float(__ldg(srow + (off >> 5)));
      const float q0 = static_cast<float>(static_cast<signed char>(q4 & 0xffu));
      const float q1 =
          static_cast<float>(static_cast<signed char>((q4 >> 8) & 0xffu));
      const float q2 =
          static_cast<float>(static_cast<signed char>((q4 >> 16) & 0xffu));
      const float q3 =
          static_cast<float>(static_cast<signed char>((q4 >> 24) & 0xffu));
#pragma unroll
      for (int t = 0; t < MaxM; ++t) {
        if (t < m) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(
              xr + static_cast<size_t>(t) * k + off));
          acc[t] = fmaf(d, q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w,
                        acc[t]);
        }
      }
    }
  }

  const float b = (bias != nullptr) ? __half2float(__ldg(bias + row)) : 0.0f;
#pragma unroll
  for (int t = 0; t < MaxM; ++t) {
    if (t < m) acc[t] = warp_reduce_sum(acc[t]) + b;
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < MaxM; ++t) {
      if (t < m) {
        if constexpr (OutFp32) {
          static_cast<float*>(output)[static_cast<size_t>(t) * n + row] = acc[t];
        } else {
          static_cast<half*>(output)[static_cast<size_t>(t) * n + row] =
              __float2half_rn(acc[t]);
        }
      }
    }
  }
}

// ============================================================================
// M > 8 tiled HMMA: BM=64 tokens x BN=128 rows x BK=32, double-buffered
//   256 threads / 8 warps = 4 token warps (16 tokens) x 2 row warps (64 rows)
//   Each warp: 2 token groups x 2 row groups (32 rows each) = 4 MmaAcc8 = 32 regs.
//   Grid: x = token tiles (inner, for L2 weight reuse), y = row tiles, z = split-K.
// ============================================================================

constexpr int kTileM = 64;
constexpr int kTileN = 128;
constexpr int kTileK = 32;

/// Conflict-free swizzle for 4 uint4 chunks (32 halfs) per row; period 32 rows,
/// and swiz32(r + 8) == swiz32(r) ^ 2, swiz32(r + 32) == swiz32(r).
__device__ __forceinline__ int hq8_swiz32(int row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

union Hq8TileSmem {
  struct {
    alignas(16) half sx[2][kTileM][32];
    alignas(16) half sw[2][kTileN][32];
  } tile;
  alignas(16) float c[kTileM][kTileN];
};

__device__ __forceinline__ uint32_t hq8_half2_word(uint32_t two, float d) {
  const float lo = static_cast<float>(static_cast<signed char>(two & 0xffu)) * d;
  const float hi =
      static_cast<float>(static_cast<signed char>((two >> 8) & 0xffu)) * d;
  return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
         (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

/// Dequantizes 8 int8 codes (two uint32 words) with block scale d into 8 FP16.
__device__ __forceinline__ uint4 hq8_dequant_8(uint32_t w0, uint32_t w1, float d) {
  return make_uint4(hq8_half2_word(w0 & 0xffffu, d),
                    hq8_half2_word(w0 >> 16, d),
                    hq8_half2_word(w1 & 0xffffu, d),
                    hq8_half2_word(w1 >> 16, d));
}

/// Scatters one MmaAcc8 (8 tokens x 32 weight rows) into C[token][row].
__device__ __forceinline__ void hq8_scatter_c(const MmaAcc8& a,
                                              float* __restrict__ c,
                                              int tok_base, int row_base,
                                              int lane) {
  const int r = ((lane & 16) >> 2) + (lane & 1);      // {0,1,4,5}
  const int q = ((lane >> 2) & 3) * 8 + (lane & 2);   // quad*8 + {0,2}
  const int r0 = tok_base + r;
  const int r2 = r0 + 2;
  const int cq = row_base + q;
  c[r0 * kTileN + cq + 0] = a.v0;
  c[r0 * kTileN + cq + 1] = a.v1;
  c[r2 * kTileN + cq + 0] = a.v2;
  c[r2 * kTileN + cq + 1] = a.v3;
  c[r0 * kTileN + cq + 4] = a.v4;
  c[r0 * kTileN + cq + 5] = a.v5;
  c[r2 * kTileN + cq + 4] = a.v6;
  c[r2 * kTileN + cq + 5] = a.v7;
}

/// Dequantizes a full 32-code block (two 16-code halves, one per `half` thread) into
/// the 4 swizzled shared chunks of row `wrow` of stage `s`.
__device__ __forceinline__ void hq8_store_w_half(Hq8TileSmem& smem, int s, int wrow,
                                                 int half, uint4 q, float d) {
  const int sw = hq8_swiz32(wrow);
  // Each thread owns 16 codes = 2 chunks of 8 halfs.
  const int c0 = (half << 1);
  // q.x,q.y -> codes 0..7 of this half; q.z,q.w -> codes 8..15.
  uint4 w0 = hq8_dequant_8(q.x, q.y, d);
  uint4 w1 = hq8_dequant_8(q.z, q.w, d);
  // Swizzled chunk slot is chunk index XOR swiz (0..3).
  *reinterpret_cast<uint4*>(&smem.tile.sw[s][wrow][(c0 ^ sw) * 8]) = w0;
  *reinterpret_cast<uint4*>(&smem.tile.sw[s][wrow][((c0 + 1) ^ sw) * 8]) = w1;
}

template <bool OutFp32>
__global__ __launch_bounds__(256, 2) void hq8_gemm_hmma_kernel(
    const half* __restrict__ xr, const signed char* __restrict__ codes,
    const half* __restrict__ scales, const half* __restrict__ bias,
    void* __restrict__ output, float* __restrict__ partials, int m, int n,
    int k, int split_k) {
  __shared__ Hq8TileSmem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tw = warp & 3;   // token warp: 16 tokens
  const int cw = warp >> 2;  // row warp: 64 output rows
  // Block index x = token tile (inner for L2 weight reuse), y = row tile, z = K split.
  const int m0 = static_cast<int>(blockIdx.x) * kTileM;
  const int n0 = static_cast<int>(blockIdx.y) * kTileN;
  const int kz = static_cast<int>(blockIdx.z);
  const int nb = k >> 5;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int in_q = (lane & 3) | ((lane & 16) >> 2);  // 0..7
  const int quad = (lane >> 2) & 3;                  // 0..3 -> 8-row group
  const int a0 = tw * 16 + in_q;                     // token row (tg 0)
  const int b0 = cw * 64 + quad * 8 + in_q;          // weight row (ng 0)
  const int sw_a0 = hq8_swiz32(a0);
  const int sw_a1 = sw_a0 ^ 2;  // swiz32(a0 + 8)
  const int sw_b0 = hq8_swiz32(b0);

  const int nt = k >> 5;
  const int t_begin = (kz * nt) / split_k;
  const int t_end = ((kz + 1) * nt) / split_k;
  const int k0p = t_begin << 5;

  // ---- Prologue: load first K32 tile straight into stage 0 ----
  {
    const int r = tid >> 2;      // 0..63 token row
    const int chunk = tid & 3;   // 0..3 chunk of 8 halfs
    uint4 v = z4;
    if (m0 + r < m) {
      v = __ldg(reinterpret_cast<const uint4*>(
          xr + static_cast<size_t>(m0 + r) * k + k0p + (chunk << 3)));
    }
    *reinterpret_cast<uint4*>(
        &smem.tile.sx[0][r][(chunk ^ hq8_swiz32(r)) * 8]) = v;

    const int wrow = tid >> 1;  // 0..127
    const int half = tid & 1;   // 0/1
    const int grow = n0 + wrow;
    uint4 q = z4;
    float d = 0.0f;
    if (grow < n) {
      q = __ldg(reinterpret_cast<const uint4*>(
          codes + static_cast<size_t>(grow) * k + k0p + (half << 4)));
      d = __half2float(
          __ldg(scales + static_cast<size_t>(grow) * nb + t_begin));
    }
    hq8_store_w_half(smem, 0, wrow, half, q, d);
  }
  __syncthreads();

  MmaAcc8 c00, c01, c10, c11;
  c00.zero();
  c01.zero();
  c10.zero();
  c11.zero();

  uint4 pa = z4;  // prefetched A tile (token rows)
  uint4 pq = z4;  // prefetched W codes (16 codes)
  float pd = 0.0f;

  int stage = 0;
  for (int t = t_begin; t < t_end; ++t) {
    const int next = t + 1;
    // Prefetch the next K32 tile into registers while the current tile is computed.
    if (next < t_end) {
      const int k0n = next << 5;
      const int r = tid >> 2;
      const int chunk = tid & 3;
      pa = z4;
      if (m0 + r < m) {
        pa = __ldg(reinterpret_cast<const uint4*>(
            xr + static_cast<size_t>(m0 + r) * k + k0n + (chunk << 3)));
      }
      const int wrow = tid >> 1;
      const int half = tid & 1;
      const int grow = n0 + wrow;
      if (grow < n) {
        pq = __ldg(reinterpret_cast<const uint4*>(
            codes + static_cast<size_t>(grow) * k + k0n + (half << 4)));
        pd = __half2float(
            __ldg(scales + static_cast<size_t>(grow) * nb + (next)));
      } else {
        pq = z4;
        pd = 0.0f;
      }
    }

    // ---- Compute the current 64x128x32 tile ----
    half* sx = &smem.tile.sx[stage][0][0];
    half* sw = &smem.tile.sw[stage][0][0];
    const uint4* sx_u4 = reinterpret_cast<const uint4*>(sx);
    const uint4* sw_u4 = reinterpret_cast<const uint4*>(sw);
    const int sx_row_u4 = 4;   // 32 halfs = 4 uint4
    const int sw_row_u4 = 4;
    const int a_row0 = a0;
    const int a_row1 = a0 + 8;
    const int b_row0 = b0;
    const int b_row1 = b0 + 32;
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      const uint4 av0 = sx_u4[a_row0 * sx_row_u4 + (k8 ^ sw_a0)];
      const uint4 av1 = sx_u4[a_row1 * sx_row_u4 + (k8 ^ sw_a1)];
      const uint4 bv0 = sw_u4[b_row0 * sw_row_u4 + (k8 ^ sw_b0)];
      const uint4 bv1 = sw_u4[b_row1 * sw_row_u4 + (k8 ^ sw_b0)];
      c00.mma(av0.x, av0.y, bv0.x, bv0.y);
      c01.mma(av0.x, av0.y, bv1.x, bv1.y);
      c10.mma(av1.x, av1.y, bv0.x, bv0.y);
      c11.mma(av1.x, av1.y, bv1.x, bv1.y);
      c00.mma(av0.z, av0.w, bv0.z, bv0.w);
      c01.mma(av0.z, av0.w, bv1.z, bv1.w);
      c10.mma(av1.z, av1.w, bv0.z, bv0.w);
      c11.mma(av1.z, av1.w, bv1.z, bv1.w);
    }

    // ---- Store the prefetched tile into the alternate shared stage ----
    if (next < t_end) {
      const int sn = stage ^ 1;
      const int r = tid >> 2;
      const int chunk = tid & 3;
      *reinterpret_cast<uint4*>(
          &smem.tile.sx[sn][r][(chunk ^ hq8_swiz32(r)) * 8]) = pa;
      const int wrow = tid >> 1;
      const int half = tid & 1;
      hq8_store_w_half(smem, sn, wrow, half, pq, pd);
      __syncthreads();
      stage = sn;
    }
  }
  __syncthreads();

  // ---- Epilogue: stage C in shared, then partial plane or final output ----
  hq8_scatter_c(c00, &smem.c[0][0], tw * 16, cw * 64, lane);
  hq8_scatter_c(c01, &smem.c[0][0], tw * 16, cw * 64 + 32, lane);
  hq8_scatter_c(c10, &smem.c[0][0], tw * 16 + 8, cw * 64, lane);
  hq8_scatter_c(c11, &smem.c[0][0], tw * 16 + 8, cw * 64 + 32, lane);
  __syncthreads();

  if (split_k > 1) {
    const size_t plane = static_cast<size_t>(m) * static_cast<size_t>(n);
    float* dst = partials + static_cast<size_t>(kz) * plane;
    for (int idx = tid; idx < kTileM * kTileN; idx += 256) {
      const int tl = idx >> 7;
      const int rl = idx & 127;
      const int t = m0 + tl;
      const int r = n0 + rl;
      if (t < m && r < n) {
        dst[static_cast<size_t>(t) * n + r] = smem.c[tl][rl];
      }
    }
  } else {
    for (int idx = tid; idx < kTileM * kTileN; idx += 256) {
      const int tl = idx >> 7;
      const int rl = idx & 127;
      const int t = m0 + tl;
      const int r = n0 + rl;
      if (t < m && r < n) {
        float v = smem.c[tl][rl];
        if (bias != nullptr) v += __half2float(__ldg(bias + r));
        if constexpr (OutFp32) {
          static_cast<float*>(output)[static_cast<size_t>(t) * n + r] = v;
        } else {
          static_cast<half*>(output)[static_cast<size_t>(t) * n + r] =
              __float2half_rn(v);
        }
      }
    }
  }
}

template <bool OutFp32>
__global__ __launch_bounds__(256, 4) void hq8_splitk_reduce_kernel(
    const float* __restrict__ partials, const half* __restrict__ bias,
    void* __restrict__ output, int m, int n, int split_k) {
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
  const size_t stride =
      static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx =
           static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
           static_cast<size_t>(threadIdx.x);
       idx < total; idx += stride) {
    float v = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      v += partials[static_cast<size_t>(s) * total + idx];
    }
    if (bias != nullptr) {
      v += __half2float(__ldg(bias + (idx % static_cast<size_t>(n))));
    }
    if constexpr (OutFp32) {
      static_cast<float*>(output)[idx] = v;
    } else {
      static_cast<half*>(output)[idx] = __float2half_rn(v);
    }
  }
}

// ============================================================================
// Host-side launch helpers
// ============================================================================

inline size_t hq8_align256(size_t v) { return (v + 255u) & ~size_t(255u); }

/// Chooses split-K for low-CTA HMMA shapes, bounded by K tiles and workspace room.
inline int hq8_choose_split_k(int m, int n, int k, size_t workspace_bytes,
                              size_t xr_bytes) {
  const int gx = (n + kTileN - 1) / kTileN;
  const int gy = (m + kTileM - 1) / kTileM;
  const int base = gx * gy;
  if (base >= 72) return 1;
  const int nt = k >> 5;
  if (nt < 2) return 1;
  int s = (80 + base - 1) / base;
  if (s < 2) s = 2;
  if (s > 8) s = 8;
  if (s > nt) s = nt;
  const size_t xr_aligned = hq8_align256(xr_bytes);
  if (xr_aligned >= workspace_bytes) return 1;
  const size_t avail = workspace_bytes - xr_aligned;
  const size_t per = static_cast<size_t>(m) * static_cast<size_t>(n) *
                     sizeof(float);
  while (s > 1 && per * static_cast<size_t>(s) > avail) --s;
  return s;
}

template <bool OutFp32>
void launch_hq8_gemv_multi(const OnecatHq8GemmDesc* desc, const float* xr,
                           cudaStream_t stream) {
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const unsigned grid = static_cast<unsigned>((n + 3) / 4);
  const auto* codes = reinterpret_cast<const signed char*>(desc->codes);
  const auto* scales = static_cast<const half*>(desc->scales);
  const auto* bias = static_cast<const half*>(desc->bias);
  if (m == 1) {
    hq8_gemv_kernel<1, OutFp32><<<grid, 128, 0, stream>>>(
        xr, codes, scales, bias, desc->output, m, n, k);
  } else if (m <= 2) {
    hq8_gemv_kernel<2, OutFp32><<<grid, 128, 0, stream>>>(
        xr, codes, scales, bias, desc->output, m, n, k);
  } else if (m <= 4) {
    hq8_gemv_kernel<4, OutFp32><<<grid, 128, 0, stream>>>(
        xr, codes, scales, bias, desc->output, m, n, k);
  } else {
    hq8_gemv_kernel<8, OutFp32><<<grid, 128, 0, stream>>>(
        xr, codes, scales, bias, desc->output, m, n, k);
  }
}

template <bool OutFp32>
void launch_hq8_hmma(const OnecatHq8GemmDesc* desc, const half* xr,
                     int split_k, float* partials, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((desc->m + kTileM - 1) / kTileM),
                  static_cast<unsigned>((desc->n + kTileN - 1) / kTileN),
                  static_cast<unsigned>(split_k));
  hq8_gemm_hmma_kernel<OutFp32><<<grid, 256, 0, stream>>>(
      xr, reinterpret_cast<const signed char*>(desc->codes),
      static_cast<const half*>(desc->scales),
      static_cast<const half*>(desc->bias), desc->output, partials, desc->m,
      desc->n, desc->k, split_k);
}

template <bool OutFp32>
void launch_hq8_splitk_reduce(const float* partials, const half* bias,
                              void* output, int m, int n, int split_k,
                              cudaStream_t stream) {
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
  const unsigned blocks =
      static_cast<unsigned>(std::min<size_t>((total + 255) / 256, 4096));
  hq8_splitk_reduce_kernel<OutFp32><<<blocks, 256, 0, stream>>>(
      partials, bias, output, m, n, split_k);
}

}  // namespace

extern "C" OnecatStatus onecat_hq8_gemm_fp16(OnecatSession sess,
                                             const OnecatHq8GemmDesc* desc,
                                             OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hq8_gemm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k <= 0 ||
      (desc->k & (kHq8Block - 1)) != 0) {
    onecat::detail::set_last_error(
        "onecat_hq8_gemm_fp16: invalid dims (need m>=0, n>=0, k>0, k%32==0)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->codes == nullptr ||
      desc->scales == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("onecat_hq8_gemm_fp16: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  // M<=8 stages FP32 WHT-32 activations (M=1 fused keeps them in shared memory but
  // still validates the same workspace contract); M>8 stages FP16 xr plus optional
  // split-K FP32 partial planes.
  const size_t xr_bytes =
      (desc->m <= 8) ? (static_cast<size_t>(desc->m) * desc->k * sizeof(float))
                     : (static_cast<size_t>(desc->m) * desc->k * sizeof(half));
  if (desc->workspace == nullptr || desc->workspace_bytes < xr_bytes) {
    onecat::detail::set_last_error(
        "onecat_hq8_gemm_fp16: workspace too small (need m*k*4 bytes for M<=8 "
        "or m*k*2 bytes for M>8)");
    return ONECAT_ERR_INVALID_ARG;
  }
  const uintptr_t in_addr = reinterpret_cast<uintptr_t>(desc->input);
  const uintptr_t code_addr = reinterpret_cast<uintptr_t>(desc->codes);
  const uintptr_t scale_addr = reinterpret_cast<uintptr_t>(desc->scales);
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(desc->output);
  const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(desc->workspace);
  const uintptr_t bias_addr = reinterpret_cast<uintptr_t>(desc->bias);
  if ((in_addr & 1u) != 0u || (code_addr & 3u) != 0u ||
      (scale_addr & 1u) != 0u || (ws_addr & 15u) != 0u ||
      (bias_addr & 1u) != 0u ||
      (desc->out_fp32 ? ((out_addr & 3u) != 0u) : ((out_addr & 1u) != 0u))) {
    onecat::detail::set_last_error(
        "onecat_hq8_gemm_fp16: misaligned tensor/workspace pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hq8_gemm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* codes = reinterpret_cast<const signed char*>(desc->codes);
  const auto* scales = static_cast<const half*>(desc->scales);
  const auto* bias = static_cast<const half*>(desc->bias);

  // 0. Large-M prefill: dequantize the weight shard to FP16 in workspace and run the
  //    shared cuBLASLt FP16 dense op (same math/rounding as the F16 dense reference).
  const size_t w_bytes =
      static_cast<size_t>(desc->n) * static_cast<size_t>(desc->k) * sizeof(half);
  const bool hybrid = desc->m >= kHybridMinM && desc->workspace_bytes >= w_bytes &&
                      (in_addr & 15u) == 0u && (out_addr & 15u) == 0u &&
                      (desc->bias == nullptr || (bias_addr & 15u) == 0u);
  if (hybrid) {
    if (sess == nullptr) {
      onecat::detail::set_last_error(
          "onecat_hq8_gemm_fp16: large-M hybrid path requires a session");
      return ONECAT_ERR_INVALID_ARG;
    }
    const int nb = desc->k >> 5;
    const size_t total_warps = static_cast<size_t>(desc->n) * nb;
    const size_t blocks = (total_warps + 7u) / 8u;
    hq8_dequant_wht32_f16_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                                   cu_stream>>>(
        codes, scales, static_cast<half*>(desc->workspace), desc->n, desc->k);
    OnecatStatus st = check_kernel_launch("hq8_dequant_wht32_f16_kernel");
    if (st != ONECAT_OK) return st;
    OnecatGemmFp16Desc g{};
    g.a = desc->input;
    g.b = desc->workspace;
    g.bias = desc->bias;
    g.c = desc->output;
    g.m = desc->m;
    g.n = desc->n;
    g.k = desc->k;
    g.alpha = 1.0f;
    g.beta = 0.0f;
    g.out_fp32 = desc->out_fp32;
    g.accumulate_fp32 = true;
    return onecat_gemm_fp16(sess, &g, stream);
  }

  // 1. M == 1 (K <= 4096): single fused WHT + GEMV launch, no workspace traffic.
  if (desc->m == 1 && desc->k <= kFusedMaxK) {
    const unsigned grid = static_cast<unsigned>((desc->n + 7) / 8);
    if (desc->out_fp32) {
      hq8_gemv_m1_fused_kernel<true><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->input), codes, scales, bias,
          desc->output, desc->n, desc->k);
    } else {
      hq8_gemv_m1_fused_kernel<false><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->input), codes, scales, bias,
          desc->output, desc->n, desc->k);
    }
    return check_kernel_launch("hq8_gemv_m1_fused_kernel");
  }

  // 2. M <= 8: FP32 WHT-32 activation kernel + warp-per-row GEMV.
  if (desc->m <= 8) {
    const int nb = desc->k >> 5;
    const int wht_warps = desc->m * nb;
    const int wht_blocks = (wht_warps + 7) / 8;
    float* xr = static_cast<float*>(desc->workspace);
    hq8_wht32_f32_kernel<<<wht_blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->input), xr, desc->m, desc->k);
    OnecatStatus st = check_kernel_launch("hq8_wht32_f32_kernel");
    if (st != ONECAT_OK) return st;
    if (desc->out_fp32) {
      launch_hq8_gemv_multi<true>(desc, xr, cu_stream);
    } else {
      launch_hq8_gemv_multi<false>(desc, xr, cu_stream);
    }
    return check_kernel_launch("hq8_gemv_kernel");
  }

  // 3. M > 8: FP16 WHT-32 activation kernel + tiled HMMA (+ split-K reduce).
  {
    const int nb = desc->k >> 5;
    const int wht_warps = desc->m * nb;
    const int wht_blocks = (wht_warps + 7) / 8;
    half* xr = static_cast<half*>(desc->workspace);
    hq8_wht32_f16_kernel<<<wht_blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->input), xr, desc->m, desc->k);
    OnecatStatus st = check_kernel_launch("hq8_wht32_f16_kernel");
    if (st != ONECAT_OK) return st;
    const int split_k = hq8_choose_split_k(desc->m, desc->n, desc->k,
                                           desc->workspace_bytes, xr_bytes);
    float* partials = nullptr;
    if (split_k > 1) {
      partials = reinterpret_cast<float*>(
          reinterpret_cast<char*>(desc->workspace) + hq8_align256(xr_bytes));
    }
    if (desc->out_fp32) {
      launch_hq8_hmma<true>(desc, xr, split_k, partials, cu_stream);
    } else {
      launch_hq8_hmma<false>(desc, xr, split_k, partials, cu_stream);
    }
    st = check_kernel_launch("hq8_gemm_hmma_kernel");
    if (st != ONECAT_OK) return st;
    if (split_k > 1) {
      if (desc->out_fp32) {
        launch_hq8_splitk_reduce<true>(partials, bias, desc->output, desc->m,
                                       desc->n, split_k, cu_stream);
      } else {
        launch_hq8_splitk_reduce<false>(partials, bias, desc->output, desc->m,
                                        desc->n, split_k, cu_stream);
      }
      return check_kernel_launch("hq8_splitk_reduce_kernel");
    }
    return ONECAT_OK;
  }
}
