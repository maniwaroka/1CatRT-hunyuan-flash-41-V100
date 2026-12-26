// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash Active Host KV tier kernels (576-F16 latent rows).
// Direct UVA access to pinned Host pages + small direct-mapped GPU hot cache.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#include "kernels/common/core_common.cuh"
#include "onecat/ops_hy41_host_kv.h"
#include "kernels/attention/hy41_host_kv_internal.h"

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kLatent = 576;
constexpr int kRowBytes = kLatent * 2;       // 1152 B FP16
constexpr int kFp8RowBytes = kLatent;        // 576 B FP8 E4M3
constexpr int kRowVec = kRowBytes / 16;      // 72 uint4 per row
constexpr int kFp8RowVec = kFp8RowBytes / 8; // 72 uint2 groups (8 FP8 bytes)
constexpr int kThreads = 128;
constexpr int kGatherThreads = 256;
constexpr int kRowsPerCta = 8;
constexpr uint32_t kHashMul = 2654435761u;
constexpr uint64_t kHotLockBit = 1ULL << 63;
// Maximum recent blocks promoted to the GPU hot mirror per multi-token scatter.
// 512 blocks = 8192 tokens: covers every supported prefill chunk (1024/2048/4096) and
// DFly draft/verify batches, so a larger hot pool fills with recent KV instead of only the
// last 512 tokens of each chunk.
constexpr int32_t kHotTailBlocksMax = 512;

/// Direct-mapped hot cache slot for virtual block `vb` (hot_capacity > 0).
__device__ __forceinline__ int32_t hot_slot_of(int32_t vb, int32_t hot_capacity) {
  return static_cast<int32_t>((static_cast<uint32_t>(vb) * kHashMul) %
                              static_cast<uint32_t>(hot_capacity));
}

__device__ __forceinline__ const uint4* hot_layer_ptr(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  const uint64_t base = __ldg(d.layer_hot_ptrs + layer);
  return reinterpret_cast<const uint4*>(base);
}

__device__ __forceinline__ uint4* hot_layer_mut(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  const uint64_t base = __ldg(d.layer_hot_ptrs + layer);
  return reinterpret_cast<uint4*>(base);
}

__device__ __forceinline__ const uint4* host_layer_ptr(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  const uint64_t base = __ldg(d.layer_host_ptrs + layer);
  return reinterpret_cast<const uint4*>(base);
}

__device__ __forceinline__ uint4* host_layer_mut(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  const uint64_t base = __ldg(d.layer_host_ptrs + layer);
  return reinterpret_cast<uint4*>(base);
}

__device__ __forceinline__ const uint8_t* host_layer_bptr(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  const uint64_t base = __ldg(d.layer_host_ptrs + layer);
  return reinterpret_cast<const uint8_t*>(base);
}

__device__ __forceinline__ uint8_t* host_layer_bmut(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  const uint64_t base = __ldg(d.layer_host_ptrs + layer);
  return reinterpret_cast<uint8_t*>(base);
}

// ---- FP8 E4M3FN static-scale-1.0 conversion (SM70-safe, deterministic) ----
// Encode matches torch float16->(clamp[-448,448])->float8_e4m3fn: sign preserved
// (incl -0 and NaN), RNE in normals and subnormals, +-inf clamps to +-448.
__device__ __forceinline__ uint8_t fp16_bits_to_e4m3fn(uint16_t hb) {
  const uint8_t sign = (hb & 0x8000u) ? 0x80u : 0u;
  const uint16_t mag = static_cast<uint16_t>(hb & 0x7fffu);
  if (mag > 0x7c00u) return static_cast<uint8_t>(sign | 0x7fu);  // NaN
  float f = __half2float(__ushort_as_half(hb));
  if (mag == 0x7c00u) f = 448.0f;  // +-inf clamps to +-448
  float a = fabsf(f);
  if (a > 448.0f) a = 448.0f;
  if (a == 0.0f) return sign;
  if (a < 0.015625f) {  // subnormal range (min normal 2^-6)
    const int q = __float2int_rn(a * 512.0f);  // units 2^-9, RNE
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  const uint32_t fb = __float_as_uint(a);
  int exp = static_cast<int>((fb >> 23) & 0xffu) - 127;
  // a in [2^exp, 2^(exp+1)); scaled = a * 2^(3-exp) in [8,16), exact exponent bump.
  const uint32_t scaled_bits =
      fb + (static_cast<uint32_t>(3 - exp) << 23);
  const float scaled = __uint_as_float(scaled_bits);
  int m = __float2int_rn(scaled) - 8;
  if (m >= 8) {
    m = 0;
    exp += 1;
  }
  int E = exp + 7;
  if (E > 15) return static_cast<uint8_t>(sign | 0x7eu);
  if (E == 15 && m > 6) m = 6;  // clamp 448
  return static_cast<uint8_t>(sign | static_cast<uint8_t>((E << 3) | m));
}

// Exact decode (every E4M3FN finite value is representable in FP16); NaN -> FP16 NaN.
__device__ __forceinline__ uint16_t e4m3fn_to_fp16_bits(uint8_t b) {
  const uint16_t sign = (b & 0x80u) ? 0x8000u : 0u;
  const uint32_t E = (static_cast<uint32_t>(b) >> 3) & 0xfu;
  const uint32_t M = static_cast<uint32_t>(b) & 0x7u;
  if (E == 15u && M == 7u) return static_cast<uint16_t>(sign | 0x7e00u);
  if (E == 0u) {
    if (M == 0u) return sign;
    int k = 0;
    while ((M >> (k + 1)) != 0u) ++k;  // 0..2
    return static_cast<uint16_t>(
        sign | static_cast<uint16_t>(((k + 6) << 10) |
                                     ((M & ((1u << k) - 1u)) << (10 - k))));
  }
  return static_cast<uint16_t>(
      sign | static_cast<uint16_t>(((E + 8u) << 10) | (M << 7)));
}

__device__ __forceinline__ uint4 fp8x8_to_fp16x8(uint2 raw) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t word = (i < 4) ? raw.x : raw.y;
    const uint8_t b =
        static_cast<uint8_t>((word >> ((i & 3) * 8)) & 0xffu);
    const uint16_t hb = e4m3fn_to_fp16_bits(b);
    if ((i & 1) == 0) {
      o[i >> 1] = hb;
    } else {
      o[i >> 1] |= static_cast<uint32_t>(hb) << 16;
    }
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

__device__ __forceinline__ uint2 fp16x8_to_fp8x8(uint4 raw) {
  uint2 o = make_uint2(0u, 0u);
  uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t src = (i < 2) ? raw.x
                         : (i < 4) ? raw.y
                         : (i < 6) ? raw.z
                                   : raw.w;
    const uint16_t hb =
        static_cast<uint16_t>((src >> ((i & 1) * 16)) & 0xffffu);
    const uint8_t b = fp16_bits_to_e4m3fn(hb);
    if (i < 4) {
      w0 |= static_cast<uint32_t>(b) << (i * 8);
    } else {
      w1 |= static_cast<uint32_t>(b) << ((i - 4) * 8);
    }
  }
  o.x = w0;
  o.y = w1;
  return o;
}

// Warp helpers: 72 8-byte/16-byte groups per row.
__device__ __forceinline__ void fp8_row_to_fp16_warp(
    const uint8_t* __restrict__ src_fp8, uint4* __restrict__ dst_fp16,
    int32_t lane) {
  const uint2* s = reinterpret_cast<const uint2*>(src_fp8);
  for (int32_t g = lane; g < kFp8RowVec; g += 32) {
    *reinterpret_cast<uint4*>(dst_fp16 + g) =
        fp8x8_to_fp16x8(__ldg(s + g));
  }
}

// Writes the authoritative Host FP8 row; when hot_fp16 != nullptr also writes the
// FP8-dequantized FP16 row into the hot mirror (never unquantized FP16), keeping
// Hot-hit and Host-hit reads bitwise identical once FP8 overflow is active.
__device__ __forceinline__ void fp16_row_to_fp8_warp(
    const uint4* __restrict__ src_fp16, uint8_t* __restrict__ dst_fp8,
    uint4* __restrict__ hot_fp16, int32_t lane) {
  uint2* d = reinterpret_cast<uint2*>(dst_fp8);
  for (int32_t g = lane; g < kFp8RowVec; g += 32) {
    const uint4 raw = __ldg(src_fp16 + g);
    const uint2 fp8 = fp16x8_to_fp8x8(raw);
    *reinterpret_cast<uint2*>(d + g) = fp8;
    if (hot_fp16 != nullptr) hot_fp16[g] = fp8x8_to_fp16x8(fp8);
  }
}

__device__ __forceinline__ void copy_row(uint4* __restrict__ dst,
                                         const uint4* __restrict__ src,
                                         int32_t tid) {
  if (tid < kRowVec) dst[tid] = __ldg(src + tid);
}

__device__ __forceinline__ void zero_row(uint4* __restrict__ dst, int32_t tid) {
  if (tid < kRowVec) dst[tid] = make_uint4(0u, 0u, 0u, 0u);
}

/// Copies one hot block (block_size * latent_dim FP16) into its Host page.
__global__ __launch_bounds__(256, 4) void hy41_host_kv_seed_kernel(
    OnecatHy41HostKvDesc d) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t total = d.num_layers * d.hot_capacity;
  if (idx >= total) return;
  const int32_t layer = idx / d.hot_capacity;
  const int32_t slot = idx - layer * d.hot_capacity;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t row_vec = static_cast<int32_t>((d.block_size * kRowVec));
  const uint4* src = hot_layer_ptr(d, layer) + static_cast<int64_t>(slot) * row_vec;
  uint4* dst = host_layer_mut(d, layer) + static_cast<int64_t>(slot) * row_vec;
  for (int32_t i = tid; i < row_vec; i += 256) dst[i] = __ldg(src + i);
  if (tid == 0) d.hot_tags[static_cast<int64_t>(layer) * d.hot_capacity + slot] = 0;
}

// FP8 host mode: one-time Fast Path -> Overflow seed converts each hot FP16 block
// into its authoritative Host FP8 page (same slot/block order as the FP16 seed).
__global__ __launch_bounds__(256, 4) void hy41_host_kv_seed_fp8_kernel(
    OnecatHy41HostKvDesc d) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t total = d.num_layers * d.hot_capacity;
  if (idx >= total) return;
  const int32_t layer = idx / d.hot_capacity;
  const int32_t slot = idx - layer * d.hot_capacity;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t groups = d.block_size * kFp8RowVec;
  uint4* hot = hot_layer_mut(d, layer) +
               static_cast<int64_t>(slot) * d.block_size * kRowVec;
  uint8_t* dst = host_layer_bmut(d, layer) +
                 static_cast<int64_t>(slot) * d.block_size * kFp8RowBytes;
  for (int32_t i = tid; i < groups; i += 256) {
    const uint4 raw = hot[i];
    const uint2 fp8 = fp16x8_to_fp8x8(raw);
    *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8) = fp8;
    // FP8 mode: hot mirror must always hold FP8-dequantized FP16 (never unquantized
    // FP16) so subsequent Host vs Hot reads are bitwise identical.
    hot[i] = fp8x8_to_fp16x8(fp8);
  }
  if (tid == 0) d.hot_tags[static_cast<int64_t>(layer) * d.hot_capacity + slot] = 0;
}

__global__ __launch_bounds__(256, 4) void hy41_host_kv_clear_kernel(
    OnecatHy41HostKvDesc d) {
  const int64_t total =
      static_cast<int64_t>(d.num_layers) * static_cast<int64_t>(d.hot_capacity);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < total;
       i += stride) {
    d.hot_tags[i] = 0;
  }
}

__device__ __forceinline__ int32_t hot_tail_tokens(const OnecatHy41HostKvDesc& d) {
  const int32_t blocks = min(d.hot_capacity, kHotTailBlocksMax);
  return blocks > 0 ? blocks * d.block_size : 0;
}

// One warp copies a 72-uint4 (1152 B) latent row with three coalesced load waves
// issued before any store (only used by the hot-tail promote phase).
__device__ __forceinline__ void copy_row_warp(const uint4* __restrict__ src,
                                              uint4* __restrict__ dst,
                                              int32_t lane) {
  uint4 v0 = __ldg(src + lane);
  uint4 v1 = __ldg(src + lane + 32);
  uint4 v2 = make_uint4(0u, 0u, 0u, 0u);
  if (lane < 8) v2 = __ldg(src + lane + 64);
  dst[lane] = v0;
  dst[lane + 32] = v1;
  if (lane < 8) dst[lane + 64] = v2;
}

// Phase P (always): one CTA per token writes the latent row to its authoritative
// Host page. allow_hot==0 keeps legacy semantics (host only + invalidate tag);
// allow_hot!=0 leaves the hot tail to the promote kernel below and invalidates a
// stale matching tag only for tokens outside that tail.
__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_scatter_kernel(
    OnecatHy41HostKvDesc d, int32_t layer, const half* __restrict__ src,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t allow_hot) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t slot = __ldg(slot_mapping + t);
  if (slot < 0) return;
  const int32_t bs = d.block_size;
  const int32_t vb = slot / bs;
  const int32_t off = slot - vb * bs;
  if (vb < 0 || vb >= d.host_pages) return;
  const int32_t hcap = d.hot_capacity;
  const int32_t hs = hcap > 0 ? hot_slot_of(vb, hcap) : -1;
  const int64_t row = static_cast<int64_t>(vb) * bs + off;
  const uint4* s = reinterpret_cast<const uint4*>(src) +
                   static_cast<int64_t>(t) * kRowVec;
  uint4* host = host_layer_mut(d, layer) + row * kRowVec;
  copy_row(host, s, tid);

  if (tid == 0 && hs >= 0) {
    uint64_t* tags = d.hot_tags + static_cast<int64_t>(layer) * hcap;
    const uint64_t tag = static_cast<uint64_t>(vb) + 1u;
    if (allow_hot == 0) {
      tags[hs] = 0;
    } else {
      const int32_t tail_tokens = hot_tail_tokens(d);
      const int32_t t_tail =
          (num_tokens > tail_tokens) ? (num_tokens - tail_tokens) : 0;
      if (t < t_tail && tags[hs] == tag) tags[hs] = 0;
    }
  }
}

// Phase H (allow_hot != 0): mirrors the last hot-tail tokens from Host pages into
// the GPU hot cache with a per-slot lock bit in the tag word. An off==0 token
// claims the slot (CAS old->lock|vb+1), copies the full block host->hot, then
// publishes vb+1; a continuation token whose slot holds vb+1 locks, mirrors its
// row, and republishes. Colliding blocks lose the CAS and safely stay Host-only;
// readers only run after this kernel, so a published tag covers every written row.
__global__ __launch_bounds__(kGatherThreads, 4) void hy41_host_kv_scatter_promote_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ slot_mapping, int32_t t_first, int32_t t_end) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t step = static_cast<int32_t>(gridDim.x) * kRowsPerCta;
  const int32_t hcap = d.hot_capacity;
  const int32_t bs = d.block_size;
  uint64_t* tags_base = d.hot_tags + static_cast<int64_t>(layer) * hcap;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * kRowsPerCta + warp;
       t < t_end; t += step) {
    if (t < t_first) continue;
    int32_t mode = 0;  // 0 skip, 1 row, 2 full block
    unsigned long long hot_addr = 0ULL;
    if (lane == 0) {
      const int32_t slot = __ldg(slot_mapping + t);
      if (slot >= 0 && hcap > 0) {
        const int32_t vb = slot / bs;
        const int32_t off = slot - vb * bs;
        if (vb >= 0 && vb < d.host_pages) {
          const uint64_t tag = static_cast<uint64_t>(vb) + 1u;
          unsigned long long* tagp = reinterpret_cast<unsigned long long*>(
              tags_base + hot_slot_of(vb, hcap));
          const uint64_t want = kHotLockBit | tag;
          for (int spin = 0; spin < 100000; ++spin) {
            const unsigned long long cur = atomicCAS(tagp, 0ULL, 0ULL);
            if (cur & kHotLockBit) continue;
            const bool eligible = (off == 0) || (cur == tag);
            if (!eligible) break;
            if (atomicCAS(tagp, cur, want) == cur) {
              const int32_t hs = hot_slot_of(vb, hcap);
              if (off == 0 && cur != tag) {
                mode = 2;
                hot_addr = reinterpret_cast<unsigned long long>(
                    hot_layer_ptr(d, layer) +
                    static_cast<int64_t>(hs) * bs * kRowVec);
              } else {
                mode = 1;
                hot_addr = reinterpret_cast<unsigned long long>(
                    hot_layer_ptr(d, layer) +
                    (static_cast<int64_t>(hs) * bs + off) * kRowVec);
              }
              break;
            }
          }
        }
      }
    }
    const int32_t mode_b = __shfl_sync(0xffffffffu, mode, 0);
    const unsigned long long hot_b =
        __shfl_sync(0xffffffffu, hot_addr, 0);
    unsigned long long host_b = 0ULL;
    if (lane == 0) {
      const int32_t slot = __ldg(slot_mapping + t);
      if (slot >= 0) {
        const int32_t vb = slot / bs;
        const int32_t off = slot - vb * bs;
        const int32_t row = (mode_b == 1) ? off : 0;
        host_b = reinterpret_cast<unsigned long long>(
            host_layer_ptr(d, layer) +
            (static_cast<int64_t>(vb) * bs + row) * kRowVec);
      }
    }
    host_b = __shfl_sync(0xffffffffu, host_b, 0);
    if (mode_b > 0 && host_b != 0ULL && hot_b != 0ULL) {
      const uint4* hb = reinterpret_cast<const uint4*>(
          static_cast<uintptr_t>(host_b));
      uint4* ob = reinterpret_cast<uint4*>(static_cast<uintptr_t>(hot_b));
      if (mode_b == 2) {
        for (int32_t r = 0; r < bs; ++r) {
          copy_row_warp(hb + static_cast<int64_t>(r) * kRowVec,
                        ob + static_cast<int64_t>(r) * kRowVec, lane);
        }
      } else {
        copy_row_warp(hb, ob, lane);
      }
      if (lane == 0) {
        const int32_t slot = __ldg(slot_mapping + t);
        const int32_t vb = slot / bs;
        unsigned long long* tagp = reinterpret_cast<unsigned long long*>(
            tags_base + hot_slot_of(vb, hcap));
        atomicExch(tagp, static_cast<unsigned long long>(vb + 1));
      }
    }
  }
}

// ---- kv_fp8 scatter (two promote phases + host-FP8 writer) ----
// P (hy41_host_kv_scatter_fp8_kernel): writes Host FP8 for every non-tail token
// (tail tokens are written by H2), invalidates stale matching tags outside the tail
// when allow_hot!=0, or legacy-clears them when allow_hot==0.
__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_scatter_fp8_kernel(
    OnecatHy41HostKvDesc d, int32_t layer, const half* __restrict__ src,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t allow_hot) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t tail_tokens = hot_tail_tokens(d);
  const int32_t t_tail =
      (allow_hot != 0 && num_tokens > tail_tokens) ? (num_tokens - tail_tokens) : 0;
  if (allow_hot != 0 && t >= t_tail) return;  // H2 writes tail Host FP8 + hot exact
  const int32_t slot = __ldg(slot_mapping + t);
  if (slot < 0) return;
  const int32_t bs = d.block_size;
  const int32_t vb = slot / bs;
  const int32_t off = slot - vb * bs;
  if (vb < 0 || vb >= d.host_pages) return;
  const uint4* s = reinterpret_cast<const uint4*>(src) +
                   static_cast<int64_t>(t) * kRowVec;
  uint8_t* host = host_layer_bmut(d, layer) +
                  (static_cast<int64_t>(vb) * bs + off) * kFp8RowBytes;
  *reinterpret_cast<uint2*>(host + static_cast<size_t>(tid) * 8) =
      fp16x8_to_fp8x8(__ldg(s + tid));
  if (tid == 0) {
    const int32_t hcap = d.hot_capacity;
    if (hcap > 0) {
      const int32_t hs = hot_slot_of(vb, hcap);
      uint64_t* tags = d.hot_tags + static_cast<int64_t>(layer) * hcap;
      const uint64_t tag = static_cast<uint64_t>(vb) + 1u;
      if (allow_hot == 0) {
        tags[hs] = 0;
      } else if (t < t_tail && tags[hs] == tag) {
        tags[hs] = 0;
      }
    }
  }
}

// H1 (hy41_host_kv_scatter_fp8_claim_kernel): an off==0 tail token claims a new
// hot block (CAS lock in the tag word), fills the FP16 hot block from the
// authoritative Host FP8 page (dequantized; tail rows are overwritten exact FP16
// by H2), and publishes the block tag. Existing tags / collisions keep the same
// safe claim-or-skip protocol as the FP16 promote kernel.
__global__ __launch_bounds__(kGatherThreads, 4) void hy41_host_kv_scatter_fp8_claim_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ slot_mapping, int32_t t_first, int32_t t_end) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t step = static_cast<int32_t>(gridDim.x) * kRowsPerCta;
  const int32_t hcap = d.hot_capacity;
  const int32_t bs = d.block_size;
  uint64_t* tags_base = d.hot_tags + static_cast<int64_t>(layer) * hcap;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * kRowsPerCta + warp;
       t < t_end; t += step) {
    if (t < t_first) continue;
    int32_t mode = 0;
    unsigned long long hot_addr = 0ULL;
    unsigned long long host_addr = 0ULL;
    if (lane == 0) {
      const int32_t slot = __ldg(slot_mapping + t);
      if (slot >= 0 && hcap > 0) {
        const int32_t vb = slot / bs;
        const int32_t off = slot - vb * bs;
        if (vb >= 0 && vb < d.host_pages && off == 0) {
          const uint64_t tag = static_cast<uint64_t>(vb) + 1u;
          const int32_t hs = hot_slot_of(vb, hcap);
          unsigned long long* tagp =
              reinterpret_cast<unsigned long long*>(tags_base + hs);
          const uint64_t want = kHotLockBit | tag;
          for (int spin = 0; spin < 100000; ++spin) {
            const unsigned long long cur = atomicCAS(tagp, 0ULL, 0ULL);
            if (cur & kHotLockBit) continue;
            if (cur == tag) break;  // already hot; H2 refreshes tail rows exact
            if (atomicCAS(tagp, cur, want) == cur) {
              mode = 2;
              hot_addr = reinterpret_cast<unsigned long long>(
                  hot_layer_mut(d, layer) +
                  static_cast<int64_t>(hs) * bs * kRowVec);
              host_addr = reinterpret_cast<unsigned long long>(
                  host_layer_bptr(d, layer) +
                  static_cast<int64_t>(vb) * bs * kFp8RowBytes);
              break;
            }
          }
        }
      }
    }
    const int32_t mode_b = __shfl_sync(0xffffffffu, mode, 0);
    const unsigned long long hot_b =
        __shfl_sync(0xffffffffu, hot_addr, 0);
    const unsigned long long host_b =
        __shfl_sync(0xffffffffu, host_addr, 0);
    if (mode_b == 2 && hot_b != 0ULL && host_b != 0ULL) {
      const uint8_t* hb = reinterpret_cast<const uint8_t*>(
          static_cast<uintptr_t>(host_b));
      uint4* ob = reinterpret_cast<uint4*>(static_cast<uintptr_t>(hot_b));
      for (int32_t r = 0; r < bs; ++r) {
        fp8_row_to_fp16_warp(hb + static_cast<int64_t>(r) * kFp8RowBytes,
                             ob + static_cast<int64_t>(r) * kRowVec, lane);
      }
      if (lane == 0) {
        const int32_t slot = __ldg(slot_mapping + t);
        const int32_t vb = slot / bs;
        unsigned long long* tagp = reinterpret_cast<unsigned long long*>(
            tags_base + hot_slot_of(vb, hcap));
        atomicExch(tagp, static_cast<unsigned long long>(vb + 1));
      }
    }
  }
}

// H2 (hy41_host_kv_scatter_fp8_write_kernel): every tail token writes its
// authoritative Host FP8 row from the FP16 source and, when its block tag is
// published (H1), writes the FP8-dequantized FP16 row into the hot cache so
// hot-hit and host-hit reads are bitwise identical (deterministic L3 restart).
__global__ __launch_bounds__(kGatherThreads, 4) void hy41_host_kv_scatter_fp8_write_kernel(
    OnecatHy41HostKvDesc d, int32_t layer, const half* __restrict__ src,
    const int32_t* __restrict__ slot_mapping, int32_t t_first, int32_t t_end) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t step = static_cast<int32_t>(gridDim.x) * kRowsPerCta;
  const int32_t hcap = d.hot_capacity;
  const int32_t bs = d.block_size;
  const uint64_t* tags_base = d.hot_tags + static_cast<int64_t>(layer) * hcap;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * kRowsPerCta + warp;
       t < t_end; t += step) {
    if (t < t_first) continue;
    int32_t mode = 0;
    unsigned long long hot_addr = 0ULL;
    unsigned long long host_addr = 0ULL;
    if (lane == 0) {
      const int32_t slot = __ldg(slot_mapping + t);
      if (slot >= 0) {
        const int32_t vb = slot / bs;
        const int32_t off = slot - vb * bs;
        if (vb >= 0 && vb < d.host_pages) {
          host_addr = reinterpret_cast<unsigned long long>(
              host_layer_bmut(d, layer) +
              (static_cast<int64_t>(vb) * bs + off) * kFp8RowBytes);
          if (hcap > 0) {
            const int32_t hs = hot_slot_of(vb, hcap);
            if (__ldg(tags_base + hs) == static_cast<uint64_t>(vb) + 1u) {
              mode = 1;
              hot_addr = reinterpret_cast<unsigned long long>(
                  hot_layer_mut(d, layer) +
                  (static_cast<int64_t>(hs) * bs + off) * kRowVec);
            }
          }
        }
      }
    }
    const int32_t mode_b = __shfl_sync(0xffffffffu, mode, 0);
    const unsigned long long hot_b =
        __shfl_sync(0xffffffffu, hot_addr, 0);
    const unsigned long long host_b =
        __shfl_sync(0xffffffffu, host_addr, 0);
    if (host_b == 0ULL) continue;
    const uint4* srow = reinterpret_cast<const uint4*>(src) +
                        static_cast<int64_t>(t) * kRowVec;
    uint4* hot_row =
        (mode_b == 1 && hot_b != 0ULL)
            ? reinterpret_cast<uint4*>(static_cast<uintptr_t>(hot_b))
            : nullptr;
    fp16_row_to_fp8_warp(
        srow, reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_b)),
        hot_row, lane);
  }
}

/// Shared row resolution for dense/sparse gather. Returns the source uint4 row.
__device__ __forceinline__ const uint4* resolve_row(const OnecatHy41HostKvDesc& d,
                                                    int32_t layer, int32_t pos,
                                                    const int32_t* __restrict__ bt,
                                                    bool* __restrict__ valid) {
  if (pos < 0) {
    *valid = false;
    return nullptr;
  }
  const int32_t bs = d.block_size;
  const int32_t blk = pos / bs;
  const int32_t off = pos - blk * bs;
  const int32_t vb = __ldg(bt + blk);
  if (vb < 0 || vb >= d.host_pages) {
    *valid = false;
    return nullptr;
  }
  *valid = true;
  const int32_t hs = d.hot_capacity > 0 ? hot_slot_of(vb, d.hot_capacity) : -1;
  if (hs >= 0) {
    const uint64_t* tags = d.hot_tags + static_cast<int64_t>(layer) * d.hot_capacity;
    if (__ldg(tags + hs) == static_cast<uint64_t>(vb) + 1u) {
      return hot_layer_ptr(d, layer) +
             (static_cast<int64_t>(hs) * bs + off) * kRowVec;
    }
  }
  return host_layer_ptr(d, layer) + (static_cast<int64_t>(vb) * bs + off) * kRowVec;
}

__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_gather_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ block_table, half* __restrict__ out,
    int32_t seq_len, int32_t start_pos) {
  const int32_t out_rows = seq_len - start_pos;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t r = static_cast<int32_t>(blockIdx.x); r < out_rows; r += stride) {
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(r) * kRowVec;
    bool valid = false;
    const uint4* src = resolve_row(d, layer, start_pos + r, block_table, &valid);
    if (valid) {
      copy_row(dst, src, tid);
    } else {
      zero_row(dst, tid);
    }
  }
}

__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_gather_sparse_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ positions, half* __restrict__ out,
    int32_t count) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t j = static_cast<int32_t>(blockIdx.x); j < count; j += stride) {
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(j) * kRowVec;
    bool valid = false;
    const uint4* src =
        resolve_row(d, layer, __ldg(positions + j), block_table, &valid);
    if (valid) {
      copy_row(dst, src, tid);
    } else {
      zero_row(dst, tid);
    }
  }
}

// ---- kv_fp8 gather dense/sparse (hot FP16 direct; host FP8 -> FP16 dequant) ----
__device__ __forceinline__ void gather_row_fp8(const OnecatHy41HostKvDesc& d,
                                               int32_t layer, int32_t pos,
                                               const int32_t* __restrict__ bt,
                                               uint4* __restrict__ dst,
                                               int32_t tid) {
  if (pos < 0) {
    zero_row(dst, tid);
    return;
  }
  const int32_t bs = d.block_size;
  const int32_t blk = pos / bs;
  const int32_t off = pos - blk * bs;
  const int32_t vb = __ldg(bt + blk);
  if (vb < 0 || vb >= d.host_pages) {
    zero_row(dst, tid);
    return;
  }
  const int32_t hcap = d.hot_capacity;
  if (hcap > 0) {
    const int32_t hs = hot_slot_of(vb, hcap);
    const uint64_t* tags =
        d.hot_tags + static_cast<int64_t>(layer) * hcap;
    if (__ldg(tags + hs) == static_cast<uint64_t>(vb) + 1u) {
      const uint4* hp = hot_layer_ptr(d, layer) +
                        (static_cast<int64_t>(hs) * bs + off) * kRowVec;
      copy_row(dst, hp, tid);
      return;
    }
  }
  const uint8_t* row = host_layer_bptr(d, layer) +
                       (static_cast<int64_t>(vb) * bs + off) * kFp8RowBytes;
  if (tid < kRowVec) {
    const uint2 raw = reinterpret_cast<const uint2*>(row)[tid];
    dst[tid] = fp8x8_to_fp16x8(raw);
  }
}

__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_gather_fp8_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ block_table, half* __restrict__ out,
    int32_t seq_len, int32_t start_pos) {
  const int32_t out_rows = seq_len - start_pos;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t r = static_cast<int32_t>(blockIdx.x); r < out_rows; r += stride) {
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(r) * kRowVec;
    gather_row_fp8(d, layer, start_pos + r, block_table, dst, tid);
  }
}

__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_gather_sparse_fp8_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ positions, half* __restrict__ out,
    int32_t count) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t j = static_cast<int32_t>(blockIdx.x); j < count; j += stride) {
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(j) * kRowVec;
    gather_row_fp8(d, layer, __ldg(positions + j), block_table, dst, tid);
  }
}

// ---- Fast-path FP8 prefix/L3 page conversion kernels ----
// Page layout: contiguous [num_layers][block_size][latent_dim] FP8 E4M3 bytes.
__global__ __launch_bounds__(256, 4) void hy41_kv_export_hot_to_fp8_page_kernel(
    OnecatHy41HostKvDesc d, int32_t block_id,
    uint8_t* __restrict__ dst_page) {
  const int32_t layer = static_cast<int32_t>(blockIdx.x);
  if (layer >= d.num_layers) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t groups = d.block_size * kFp8RowVec;
  const uint4* src = hot_layer_ptr(d, layer) +
                     static_cast<int64_t>(block_id) * d.block_size * kRowVec;
  uint8_t* dst = dst_page +
                 static_cast<int64_t>(layer) * d.block_size * kFp8RowBytes;
  for (int32_t i = tid; i < groups; i += 256) {
    *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8) =
        fp16x8_to_fp8x8(__ldg(src + i));
  }
}

__global__ __launch_bounds__(256, 4) void hy41_kv_import_fp8_page_to_hot_kernel(
    OnecatHy41HostKvDesc d, int32_t block_id,
    const uint8_t* __restrict__ src_page) {
  const int32_t layer = static_cast<int32_t>(blockIdx.x);
  if (layer >= d.num_layers) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t groups = d.block_size * kFp8RowVec;
  const uint8_t* src = src_page +
                       static_cast<int64_t>(layer) * d.block_size * kFp8RowBytes;
  uint4* dst = hot_layer_mut(d, layer) +
               static_cast<int64_t>(block_id) * d.block_size * kRowVec;
  for (int32_t i = tid; i < groups; i += 256) {
    dst[i] = fp8x8_to_fp16x8(
        reinterpret_cast<const uint2*>(src + static_cast<size_t>(i) * 8)[0]);
  }
}

bool valid_layer(const OnecatHy41HostKvDesc* d, int32_t layer) {
  return d->num_layers > 0 && layer >= 0 && layer < d->num_layers;
}

bool valid_codec(const OnecatHy41HostKvDesc* d) {
  if (d->kv_fp8 < 0 || d->kv_fp8 > 1 || d->kv_hq8 < 0 || d->kv_hq8 > 1)
    return false;
  return !(d->kv_fp8 != 0 && d->kv_hq8 != 0);
}

bool valid_fp8_geometry(const OnecatHy41HostKvDesc* d, int32_t block_id) {
  return d->kv_fp8 != 0 && d->kv_hq8 == 0 && d->num_layers > 0 &&
         d->hot_capacity > 0 && d->block_size > 0 && d->latent_dim == kLatent &&
         block_id >= 0 && block_id <= d->hot_capacity &&
         d->layer_hot_ptrs != nullptr;
}

bool valid_hq8_geometry(const OnecatHy41HostKvDesc* d, int32_t block_id) {
  return d->kv_hq8 != 0 && d->kv_fp8 == 0 && d->num_layers > 0 &&
         d->hot_capacity > 0 && d->block_size > 0 && d->latent_dim == kLatent &&
         block_id >= 0 && block_id <= d->hot_capacity &&
         d->layer_hot_ptrs != nullptr;
}

}  // namespace

extern "C" {

OnecatStatus onecat_hy41_host_kv_seed(const OnecatHy41HostKvDesc* desc,
                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_seed: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_layers <= 0 || desc->host_pages <= 0 || desc->hot_capacity <= 0 ||
      desc->block_size <= 0 || desc->latent_dim != kLatent ||
      !valid_codec(desc)) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_seed: invalid geometry");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layer_host_ptrs == nullptr || desc->layer_hot_ptrs == nullptr ||
      desc->hot_tags == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_seed: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->hot_capacity > desc->host_pages) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_seed: hot_capacity exceeds host_pages");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hy41_host_kv_seed");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t blocks = desc->num_layers * desc->hot_capacity;
  if (desc->kv_hq8 != 0) {
    return onecat::hy41_hq8::launch_seed(*desc, cu_stream);
  }
  if (desc->kv_fp8 != 0) {
    hy41_host_kv_seed_fp8_kernel<<<blocks, 256, 0, cu_stream>>>(*desc);
    return check_kernel_launch("hy41_host_kv_seed_fp8_kernel");
  }
  hy41_host_kv_seed_kernel<<<blocks, 256, 0, cu_stream>>>(*desc);
  return check_kernel_launch("hy41_host_kv_seed_kernel");
}

OnecatStatus onecat_hy41_host_kv_clear_hot(const OnecatHy41HostKvDesc* desc,
                                           OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_clear_hot: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_layers <= 0 || desc->hot_capacity < 0 ||
      desc->latent_dim != kLatent || !valid_codec(desc)) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_clear_hot: invalid geometry");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->hot_capacity == 0) return ONECAT_OK;
  if (desc->hot_tags == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_clear_hot: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hy41_host_kv_clear_hot");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t total =
      static_cast<int64_t>(desc->num_layers) * desc->hot_capacity;
  const int32_t blocks =
      std::min<int32_t>(static_cast<int32_t>((total + 255) / 256), 65535);
  hy41_host_kv_clear_kernel<<<blocks, 256, 0, cu_stream>>>(*desc);
  return check_kernel_launch("hy41_host_kv_clear_kernel");
}

OnecatStatus onecat_hy41_host_kv_scatter(const OnecatHy41HostKvDesc* desc,
                                         int32_t layer, const void* src,
                                         const int32_t* slot_mapping,
                                         int32_t num_tokens, int32_t allow_hot,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_scatter: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_layer(desc, layer) || desc->host_pages <= 0 ||
      desc->block_size <= 0 || desc->latent_dim != kLatent || num_tokens < 0 ||
      !valid_codec(desc)) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_scatter: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (src == nullptr || slot_mapping == nullptr ||
      desc->layer_host_ptrs == nullptr || desc->layer_hot_ptrs == nullptr ||
      desc->hot_tags == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_scatter: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hy41_host_kv_scatter");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t blocks = std::min<int32_t>(num_tokens, 65535);
  if (desc->kv_hq8 != 0) {
    return onecat::hy41_hq8::launch_scatter(
        *desc, layer, static_cast<const half*>(src), slot_mapping, num_tokens,
        allow_hot, cu_stream);
  }
  if (desc->kv_fp8 != 0) {
    hy41_host_kv_scatter_fp8_kernel<<<blocks, kThreads, 0, cu_stream>>>(
        *desc, layer, static_cast<const half*>(src), slot_mapping, num_tokens,
        allow_hot);
    OnecatStatus pst = check_kernel_launch("hy41_host_kv_scatter_fp8_kernel");
    if (pst != ONECAT_OK) return pst;
    if (allow_hot != 0 && desc->hot_capacity > 0 && num_tokens > 0) {
      const int32_t tail_blocks =
          std::min<int32_t>(desc->hot_capacity, kHotTailBlocksMax);
      const int32_t tail_tokens = tail_blocks * desc->block_size;
      const int32_t t_first =
          (num_tokens > tail_tokens) ? (num_tokens - tail_tokens) : 0;
      const int32_t count = num_tokens - t_first;
      const int32_t pblocks = std::min<int32_t>(
          (count + kRowsPerCta - 1) / kRowsPerCta, 65535);
      const int32_t gblocks = pblocks < 1 ? 1 : pblocks;
      hy41_host_kv_scatter_fp8_claim_kernel<<<gblocks, kGatherThreads, 0,
                                              cu_stream>>>(
          *desc, layer, slot_mapping, t_first, num_tokens);
      OnecatStatus h1 =
          check_kernel_launch("hy41_host_kv_scatter_fp8_claim_kernel");
      if (h1 != ONECAT_OK) return h1;
      hy41_host_kv_scatter_fp8_write_kernel<<<gblocks, kGatherThreads, 0,
                                              cu_stream>>>(
          *desc, layer, static_cast<const half*>(src), slot_mapping, t_first,
          num_tokens);
      return check_kernel_launch("hy41_host_kv_scatter_fp8_write_kernel");
    }
    return pst;
  }
  hy41_host_kv_scatter_kernel<<<blocks, kThreads, 0, cu_stream>>>(
      *desc, layer, static_cast<const half*>(src), slot_mapping, num_tokens,
      allow_hot);
  OnecatStatus pst = check_kernel_launch("hy41_host_kv_scatter_kernel");
  if (pst != ONECAT_OK) return pst;
  if (allow_hot != 0 && desc->hot_capacity > 0 && num_tokens > 0) {
    const int32_t tail_blocks =
        std::min<int32_t>(desc->hot_capacity, kHotTailBlocksMax);
    const int32_t tail_tokens = tail_blocks * desc->block_size;
    const int32_t t_first =
        (num_tokens > tail_tokens) ? (num_tokens - tail_tokens) : 0;
    const int32_t count = num_tokens - t_first;
    const int32_t pblocks = std::min<int32_t>(
        (count + kRowsPerCta - 1) / kRowsPerCta, 65535);
    hy41_host_kv_scatter_promote_kernel<<<pblocks < 1 ? 1 : pblocks,
                                          kGatherThreads, 0, cu_stream>>>(
        *desc, layer, slot_mapping, t_first, num_tokens);
    return check_kernel_launch("hy41_host_kv_scatter_promote_kernel");
  }
  return pst;
}

OnecatStatus onecat_hy41_host_kv_gather(const OnecatHy41HostKvDesc* desc,
                                        int32_t layer,
                                        const int32_t* block_table, void* out,
                                        int32_t seq_len, int32_t start_pos,
                                        OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_gather: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_layer(desc, layer) || desc->host_pages <= 0 ||
      desc->block_size <= 0 || desc->latent_dim != kLatent || seq_len < 0 ||
      start_pos < 0 || !valid_codec(desc)) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_gather: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (start_pos >= seq_len) return ONECAT_OK;
  if (block_table == nullptr || out == nullptr ||
      desc->layer_host_ptrs == nullptr || desc->layer_hot_ptrs == nullptr ||
      desc->hot_tags == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_host_kv_gather: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "hy41_host_kv_gather");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t out_rows = seq_len - start_pos;
  const int32_t blocks = std::min<int32_t>(out_rows, 65535);
  if (desc->kv_hq8 != 0) {
    return onecat::hy41_hq8::launch_gather(
        *desc, layer, block_table, static_cast<half*>(out), seq_len, start_pos,
        cu_stream);
  }
  if (desc->kv_fp8 != 0) {
    hy41_host_kv_gather_fp8_kernel<<<blocks, kThreads, 0, cu_stream>>>(
        *desc, layer, block_table, static_cast<half*>(out), seq_len, start_pos);
    return check_kernel_launch("hy41_host_kv_gather_fp8_kernel");
  }
  hy41_host_kv_gather_kernel<<<blocks, kThreads, 0, cu_stream>>>(
      *desc, layer, block_table, static_cast<half*>(out), seq_len, start_pos);
  return check_kernel_launch("hy41_host_kv_gather_kernel");
}

OnecatStatus onecat_hy41_host_kv_gather_sparse(
    const OnecatHy41HostKvDesc* desc, int32_t layer,
    const int32_t* block_table, const int32_t* positions, void* out,
    int32_t count, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_gather_sparse: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_layer(desc, layer) || desc->host_pages <= 0 ||
      desc->block_size <= 0 || desc->latent_dim != kLatent || count < 0 ||
      !valid_codec(desc)) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_gather_sparse: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) return ONECAT_OK;
  if (block_table == nullptr || positions == nullptr || out == nullptr ||
      desc->layer_host_ptrs == nullptr || desc->layer_hot_ptrs == nullptr ||
      desc->hot_tags == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_host_kv_gather_sparse: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "hy41_host_kv_gather_sparse");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t blocks = std::min<int32_t>(count, 65535);
  if (desc->kv_hq8 != 0) {
    return onecat::hy41_hq8::launch_gather_sparse(
        *desc, layer, block_table, positions, static_cast<half*>(out), count,
        cu_stream);
  }
  if (desc->kv_fp8 != 0) {
    hy41_host_kv_gather_sparse_fp8_kernel<<<blocks, kThreads, 0, cu_stream>>>(
        *desc, layer, block_table, positions, static_cast<half*>(out), count);
    return check_kernel_launch("hy41_host_kv_gather_sparse_fp8_kernel");
  }
  hy41_host_kv_gather_sparse_kernel<<<blocks, kThreads, 0, cu_stream>>>(
      *desc, layer, block_table, positions, static_cast<half*>(out), count);
  return check_kernel_launch("hy41_host_kv_gather_sparse_kernel");
}

OnecatStatus onecat_hy41_kv_export_hot_to_fp8_page(
    const OnecatHy41HostKvDesc* desc, int32_t block_id,
    void* dst_host_page, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_fp8_page: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_fp8_geometry(desc, block_id)) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_fp8_page: invalid geometry/block_id");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (dst_host_page == nullptr ||
      (reinterpret_cast<uintptr_t>(dst_host_page) & 7u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_fp8_page: null/unaligned host page");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "hy41_kv_export_hot_to_fp8_page");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  hy41_kv_export_hot_to_fp8_page_kernel<<<desc->num_layers, 256, 0, cu_stream>>>(
      *desc, block_id, static_cast<uint8_t*>(dst_host_page));
  return check_kernel_launch("hy41_kv_export_hot_to_fp8_page_kernel");
}

OnecatStatus onecat_hy41_kv_import_fp8_page_to_hot(
    const OnecatHy41HostKvDesc* desc, const void* src_host_page,
    int32_t block_id, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_fp8_page_to_hot: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_fp8_geometry(desc, block_id)) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_fp8_page_to_hot: invalid geometry/block_id");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (src_host_page == nullptr ||
      (reinterpret_cast<uintptr_t>(src_host_page) & 7u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_fp8_page_to_hot: null/unaligned host page");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "hy41_kv_import_fp8_page_to_hot");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  hy41_kv_import_fp8_page_to_hot_kernel<<<desc->num_layers, 256, 0, cu_stream>>>(
      *desc, block_id, static_cast<const uint8_t*>(src_host_page));
  return check_kernel_launch("hy41_kv_import_fp8_page_to_hot_kernel");
}

OnecatStatus onecat_hy41_kv_export_hot_to_hq8_page(
    const OnecatHy41HostKvDesc* desc, int32_t block_id,
    void* dst_host_page, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_hq8_page: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_hq8_geometry(desc, block_id)) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_hq8_page: invalid geometry/block_id");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (dst_host_page == nullptr ||
      (reinterpret_cast<uintptr_t>(dst_host_page) & 7u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_hq8_page: null/unaligned host page");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "hy41_kv_export_hot_to_hq8_page");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return onecat::hy41_hq8::launch_export_page(*desc, block_id, dst_host_page,
                                              cu_stream);
}

OnecatStatus onecat_hy41_kv_import_hq8_page_to_hot(
    const OnecatHy41HostKvDesc* desc, int32_t block_id,
    const void* src_host_page, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_hq8_page_to_hot: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!valid_hq8_geometry(desc, block_id)) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_hq8_page_to_hot: invalid geometry/block_id");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (src_host_page == nullptr ||
      (reinterpret_cast<uintptr_t>(src_host_page) & 7u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_hq8_page_to_hot: null/unaligned host page");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "hy41_kv_import_hq8_page_to_hot");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return onecat::hy41_hq8::launch_import_page(*desc, block_id, src_host_page,
                                              cu_stream);
}

}  // extern "C"
