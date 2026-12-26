// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Hy4.1-flash Active Host-KV tier — HQ8-like-A host codec kernels (int8 cmpr/kpe +
// two FP16 scales; no WHT). Split from hy41_host_kv.cu to keep per-file LOC bounded.
#include "kernels/attention/hy41_host_kv_internal.h"

#include "onecat/ops_hy41_host_kv.h"

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kLatent = 576;
constexpr int kRowBytes = kLatent * 2;
constexpr int kRowVec = kRowBytes / 16;
constexpr int kThreads = 128;
constexpr int kGatherThreads = 256;
constexpr int kRowsPerCta = 8;
constexpr uint32_t kHashMul = 2654435761u;
constexpr uint64_t kHotLockBit = 1ULL << 63;
constexpr int32_t kHotTailBlocksMax = 512;

__device__ __forceinline__ int32_t hot_slot_of(int32_t vb, int32_t hot_capacity) {
  return static_cast<int32_t>((static_cast<uint32_t>(vb) * kHashMul) %
                              static_cast<uint32_t>(hot_capacity));
}

__device__ __forceinline__ const uint4* hot_layer_ptr(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  return reinterpret_cast<const uint4*>(__ldg(d.layer_hot_ptrs + layer));
}

__device__ __forceinline__ uint4* hot_layer_mut(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  return reinterpret_cast<uint4*>(__ldg(d.layer_hot_ptrs + layer));
}

__device__ __forceinline__ const uint8_t* host_layer_bptr(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  return reinterpret_cast<const uint8_t*>(__ldg(d.layer_host_ptrs + layer));
}

__device__ __forceinline__ uint8_t* host_layer_bmut(
    const OnecatHy41HostKvDesc& d, int32_t layer) {
  return reinterpret_cast<uint8_t*>(__ldg(d.layer_host_ptrs + layer));
}

__device__ __forceinline__ void copy_row(uint4* __restrict__ dst,
                                         const uint4* __restrict__ src,
                                         int32_t tid) {
  if (tid < kRowVec) dst[tid] = __ldg(src + tid);
}

__device__ __forceinline__ void zero_row(uint4* __restrict__ dst, int32_t tid) {
  if (tid < kRowVec) dst[tid] = make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ int32_t hot_tail_tokens(const OnecatHy41HostKvDesc& d) {
  const int32_t blocks = min(d.hot_capacity, kHotTailBlocksMax);
  return blocks > 0 ? blocks * d.block_size : 0;
}

// ---- HQ8-like-A helpers: cmpr512 + kpe64 symmetric int8 [-127,127] + 2 FP16 scales ----
constexpr int32_t kHq8CmprGroups = 64;   // 512 elements / 8
constexpr int32_t kHq8TotalGroups = 72;  // 576 elements / 8

struct Hq8TokenShared {
  float wmax_c[4];
  float wmax_k[4];
};

__device__ __forceinline__ float half_abs_u4_max(uint4 raw) {
  float m = 0.0f;
  const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t h0 = static_cast<uint16_t>(w[i] & 0xffffu);
    const uint16_t h1 = static_cast<uint16_t>(w[i] >> 16);
    m = fmaxf(m, fabsf(__half2float(__ushort_as_half(h0))));
    m = fmaxf(m, fabsf(__half2float(__ushort_as_half(h1))));
  }
  return m;
}

__device__ __forceinline__ half hq8_scale_from_max(float max_abs) {
  return (max_abs > 0.0f) ? __float2half_rn(max_abs / 127.0f)
                          : __float2half_rn(0.0f);
}

// Quantizes 8 FP16 values with the FP16-rounded scale held in FP32 (`scale_f`).
__device__ __forceinline__ uint2 fp16x8_to_hq8x8(uint4 raw, float scale_f) {
  uint32_t w0 = 0u, w1 = 0u;
  const bool positive = scale_f > 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t src = (i < 2) ? raw.x
                         : (i < 4) ? raw.y
                         : (i < 6) ? raw.z
                                   : raw.w;
    const uint16_t hb =
        static_cast<uint16_t>((src >> ((i & 1) * 16)) & 0xffffu);
    int q = 0;
    if (positive) {
      const float val = __half2float(__ushort_as_half(hb));
      q = __float2int_rn(val / scale_f);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
    }
    const uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(q & 0xff));
    if (i < 4) {
      w0 |= b << (i * 8);
    } else {
      w1 |= b << ((i - 4) * 8);
    }
  }
  return make_uint2(w0, w1);
}

// Dequantizes 8 int8 codes: half(float(q) * scale_f).
__device__ __forceinline__ uint4 hq8x8_to_fp16x8(uint2 raw, float scale_f) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t word = (i < 4) ? raw.x : raw.y;
    const int8_t q = static_cast<int8_t>((word >> ((i & 3) * 8)) & 0xffu);
    const uint16_t hb = __half_as_ushort(
        __float2half_rn(static_cast<float>(q) * scale_f));
    if ((i & 1) == 0) {
      o[i >> 1] = hb;
    } else {
      o[i >> 1] |= static_cast<uint32_t>(hb) << 16;
    }
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// Per-token CTA quantizer (128 threads): max_abs per part -> FP16 scale -> codes.
// Writes [codes bs*576][scales bs*2 fp16] row `off` of `dst_block`, and when
// `hot_row != nullptr` also writes the FP8-style deterministic dequantized FP16
// row into the hot cache. `src_row` is a 576-FP16 row as 72 uint4.
__device__ __forceinline__ void hq8_quantize_row_cta(
    const uint4* __restrict__ src_row, uint8_t* __restrict__ dst_block,
    int32_t off, int32_t bs, uint4* __restrict__ hot_row,
    Hq8TokenShared* __restrict__ sh) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  float local_c = 0.0f, local_k = 0.0f;
  if (tid < kHq8TotalGroups) {
    raw = __ldg(src_row + tid);
    const float m = half_abs_u4_max(raw);
    if (tid < kHq8CmprGroups) {
      local_c = m;
    } else {
      local_k = m;
    }
  }
  float wc = local_c, wk = local_k;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    wc = fmaxf(wc, __shfl_xor_sync(0xffffffffu, wc, o));
    wk = fmaxf(wk, __shfl_xor_sync(0xffffffffu, wk, o));
  }
  if (lane == 0) {
    sh->wmax_c[warp] = wc;
    sh->wmax_k[warp] = wk;
  }
  __syncthreads();
  float max_c = 0.0f, max_k = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    max_c = fmaxf(max_c, sh->wmax_c[w]);
    max_k = fmaxf(max_k, sh->wmax_k[w]);
  }
  const half sc_h = hq8_scale_from_max(max_c);
  const half sk_h = hq8_scale_from_max(max_k);
  const float sc_f = __half2float(sc_h);
  const float sk_f = __half2float(sk_h);
  if (tid == 0) {
    const uint32_t bits =
        static_cast<uint32_t>(__half_as_ushort(sc_h)) |
        (static_cast<uint32_t>(__half_as_ushort(sk_h)) << 16);
    *reinterpret_cast<uint32_t*>(dst_block +
                                 static_cast<size_t>(bs) * kLatent +
                                 static_cast<size_t>(off) * 4) = bits;
  }
  if (tid < kHq8TotalGroups) {
    const float sf = (tid < kHq8CmprGroups) ? sc_f : sk_f;
    const uint2 q = fp16x8_to_hq8x8(raw, sf);
    *reinterpret_cast<uint2*>(dst_block +
                              static_cast<size_t>(off) * kLatent +
                              static_cast<size_t>(tid) * 8) = q;
    if (hot_row != nullptr) {
      hot_row[tid] = hq8x8_to_fp16x8(q, sf);
    }
  }
  __syncthreads();
}

// Dequantizes a whole Host HQ8 block (16 token rows) into the FP16 hot block.
__device__ __forceinline__ void hq8_block_to_fp16_warp(
    const uint8_t* __restrict__ host_block, int32_t bs,
    uint4* __restrict__ hot_block, int32_t lane) {
  const uint32_t* scales = reinterpret_cast<const uint32_t*>(
      host_block + static_cast<size_t>(bs) * kLatent);
  for (int32_t r = 0; r < bs; ++r) {
    const uint32_t sbits = scales[r];
    const float sc = __half2float(
        __ushort_as_half(static_cast<uint16_t>(sbits & 0xffffu)));
    const float sk = __half2float(
        __ushort_as_half(static_cast<uint16_t>(sbits >> 16)));
    const uint2* codes = reinterpret_cast<const uint2*>(
        host_block + static_cast<size_t>(r) * kLatent);
    uint4* hot_row = hot_block + static_cast<size_t>(r) * kRowVec;
    for (int32_t g = lane; g < kHq8TotalGroups; g += 32) {
      const float sf = (g < kHq8CmprGroups) ? sc : sk;
      hot_row[g] = hq8x8_to_fp16x8(__ldg(codes + g), sf);
    }
  }
}

// HQ8 host mode: one-time Fast Path -> Overflow seed quantizes each hot FP16 block
// to Host HQ8 (codes+scales) and rewrites every hot row with its dequantized HQ8
// value so hot-hit and host-hit reads are bitwise identical once overflow is active.
__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_seed_hq8_kernel(
    OnecatHy41HostKvDesc d) {
  __shared__ Hq8TokenShared sh;
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t total = d.num_layers * d.hot_capacity;
  if (idx >= total) return;
  const int32_t layer = idx / d.hot_capacity;
  const int32_t slot = idx - layer * d.hot_capacity;
  const int32_t bs = d.block_size;
  uint8_t* host_block =
      host_layer_bmut(d, layer) +
      static_cast<int64_t>(slot) * bs * (kLatent + 4);
  uint4* hot_block = hot_layer_mut(d, layer) +
                     static_cast<int64_t>(slot) * bs * kRowVec;
  for (int32_t off = 0; off < bs; ++off) {
    const uint4* src = hot_block + static_cast<int64_t>(off) * kRowVec;
    hq8_quantize_row_cta(src, host_block, off, bs,
                         hot_block + static_cast<int64_t>(off) * kRowVec, &sh);
  }
  if (threadIdx.x == 0)
    d.hot_tags[static_cast<int64_t>(layer) * d.hot_capacity + slot] = 0;
}

// ---- kv_hq8 scatter (CTA-per-token quantizer P + tail H2, warp claim H1) ----
__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_scatter_hq8_kernel(
    OnecatHy41HostKvDesc d, int32_t layer, const half* __restrict__ src,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t allow_hot) {
  __shared__ Hq8TokenShared sh;
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t tail_tokens = hot_tail_tokens(d);
  const int32_t t_tail =
      (allow_hot != 0 && num_tokens > tail_tokens) ? (num_tokens - tail_tokens) : 0;
  if (allow_hot != 0 && t >= t_tail) return;  // H2 writes tail Host + hot dequant
  const int32_t slot = __ldg(slot_mapping + t);
  if (slot < 0) return;
  const int32_t bs = d.block_size;
  const int32_t vb = slot / bs;
  const int32_t off = slot - vb * bs;
  if (vb < 0 || vb >= d.host_pages) return;
  const uint4* src_row =
      reinterpret_cast<const uint4*>(src) + static_cast<int64_t>(t) * kRowVec;
  uint8_t* host_block = host_layer_bmut(d, layer) +
                        static_cast<int64_t>(vb) * bs * (kLatent + 4);
  hq8_quantize_row_cta(src_row, host_block, off, bs, nullptr, &sh);
  if (threadIdx.x == 0) {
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

// HQ8 tail writer H2: quantizes every tail token into the authoritative Host block
// and, when its block tag is published (H1), writes the dequantized FP16 row into
// the hot cache (never unquantized FP16).
__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_scatter_hq8_tail_kernel(
    OnecatHy41HostKvDesc d, int32_t layer, const half* __restrict__ src,
    const int32_t* __restrict__ slot_mapping, int32_t t_first, int32_t t_end) {
  __shared__ Hq8TokenShared sh;
  const int32_t t = t_first + static_cast<int32_t>(blockIdx.x);
  if (t >= t_end) return;
  const int32_t slot = __ldg(slot_mapping + t);
  if (slot < 0) return;
  const int32_t bs = d.block_size;
  const int32_t vb = slot / bs;
  const int32_t off = slot - vb * bs;
  if (vb < 0 || vb >= d.host_pages) return;
  uint4* hot_row = nullptr;
  const int32_t hcap = d.hot_capacity;
  if (hcap > 0) {
    const int32_t hs = hot_slot_of(vb, hcap);
    const uint64_t* tags =
        d.hot_tags + static_cast<int64_t>(layer) * hcap;
    if (__ldg(tags + hs) == static_cast<uint64_t>(vb) + 1u) {
      hot_row = hot_layer_mut(d, layer) +
                (static_cast<int64_t>(hs) * bs + off) * kRowVec;
    }
  }
  const uint4* src_row =
      reinterpret_cast<const uint4*>(src) + static_cast<int64_t>(t) * kRowVec;
  uint8_t* host_block = host_layer_bmut(d, layer) +
                        static_cast<int64_t>(vb) * bs * (kLatent + 4);
  hq8_quantize_row_cta(src_row, host_block, off, bs, hot_row, &sh);
}

// HQ8 H1 claim (same CAS-lock/collision protocol as FP8): off==0 tail token
// claims a new hot block, dequantizes the full Host HQ8 block into the FP16 hot
// block, and publishes its tag.
__global__ __launch_bounds__(kGatherThreads, 4) void hy41_host_kv_scatter_hq8_claim_kernel(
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
            if (cur == tag) break;
            if (atomicCAS(tagp, cur, want) == cur) {
              mode = 2;
              hot_addr = reinterpret_cast<unsigned long long>(
                  hot_layer_mut(d, layer) +
                  static_cast<int64_t>(hs) * bs * kRowVec);
              host_addr = reinterpret_cast<unsigned long long>(
                  host_layer_bptr(d, layer) +
                  static_cast<int64_t>(vb) * bs * (kLatent + 4));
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
      hq8_block_to_fp16_warp(
          reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(host_b)), bs,
          reinterpret_cast<uint4*>(static_cast<uintptr_t>(hot_b)), lane);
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

// ---- kv_hq8 gather dense/sparse ----
__device__ __forceinline__ void gather_row_hq8(const OnecatHy41HostKvDesc& d,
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
    const uint64_t* tags = d.hot_tags + static_cast<int64_t>(layer) * hcap;
    if (__ldg(tags + hs) == static_cast<uint64_t>(vb) + 1u) {
      const uint4* hp = hot_layer_ptr(d, layer) +
                        (static_cast<int64_t>(hs) * bs + off) * kRowVec;
      copy_row(dst, hp, tid);
      return;
    }
  }
  if (tid < kRowVec) {
    const uint8_t* block = host_layer_bptr(d, layer) +
                           static_cast<int64_t>(vb) * bs * (kLatent + 4);
    const uint32_t sbits =
        reinterpret_cast<const uint32_t*>(block +
                                          static_cast<size_t>(bs) * kLatent)[off];
    const float sc = __half2float(
        __ushort_as_half(static_cast<uint16_t>(sbits & 0xffffu)));
    const float sk = __half2float(
        __ushort_as_half(static_cast<uint16_t>(sbits >> 16)));
    const uint2 raw = reinterpret_cast<const uint2*>(
        block + static_cast<size_t>(off) * kLatent)[tid];
    const float sf = (tid < kHq8CmprGroups) ? sc : sk;
    dst[tid] = hq8x8_to_fp16x8(raw, sf);
  }
}

__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_gather_hq8_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ block_table, half* __restrict__ out,
    int32_t seq_len, int32_t start_pos) {
  const int32_t out_rows = seq_len - start_pos;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t r = static_cast<int32_t>(blockIdx.x); r < out_rows; r += stride) {
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(r) * kRowVec;
    gather_row_hq8(d, layer, start_pos + r, block_table, dst, tid);
  }
}

__global__ __launch_bounds__(kThreads, 4) void hy41_host_kv_gather_sparse_hq8_kernel(
    OnecatHy41HostKvDesc d, int32_t layer,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ positions, half* __restrict__ out,
    int32_t count) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kRowVec) return;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t j = static_cast<int32_t>(blockIdx.x); j < count; j += stride) {
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(j) * kRowVec;
    gather_row_hq8(d, layer, __ldg(positions + j), block_table, dst, tid);
  }
}

// ---- Fast-path HQ8 page conversion kernels ----
// Page layout per layer: [codes block_size*576 int8][scales block_size*2 fp16].
__global__ __launch_bounds__(kThreads, 4) void hy41_kv_export_hot_to_hq8_page_kernel(
    OnecatHy41HostKvDesc d, int32_t block_id,
    uint8_t* __restrict__ dst_page) {
  __shared__ Hq8TokenShared sh;
  const int32_t bs = d.block_size;
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = idx / bs;
  const int32_t off = idx - layer * bs;
  if (layer >= d.num_layers) return;
  const uint4* src_row = reinterpret_cast<const uint4*>(
      reinterpret_cast<const half*>(hot_layer_ptr(d, layer)) +
      (static_cast<int64_t>(block_id) * bs + off) * kLatent);
  uint8_t* dst_layer =
      dst_page + static_cast<int64_t>(layer) * bs * (kLatent + 4);
  hq8_quantize_row_cta(src_row, dst_layer, off, bs, nullptr, &sh);
}

__global__ __launch_bounds__(kThreads, 4) void hy41_kv_import_hq8_page_to_hot_kernel(
    OnecatHy41HostKvDesc d, int32_t block_id,
    const uint8_t* __restrict__ src_page) {
  const int32_t bs = d.block_size;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = idx / bs;
  const int32_t off = idx - layer * bs;
  if (layer >= d.num_layers || tid >= kRowVec) return;
  const uint8_t* dst_layer =
      src_page + static_cast<int64_t>(layer) * bs * (kLatent + 4);
  const uint32_t sbits =
      reinterpret_cast<const uint32_t*>(dst_layer +
                                        static_cast<size_t>(bs) * kLatent)[off];
  const float sc = __half2float(
      __ushort_as_half(static_cast<uint16_t>(sbits & 0xffffu)));
  const float sk = __half2float(
      __ushort_as_half(static_cast<uint16_t>(sbits >> 16)));
  const uint2 raw = reinterpret_cast<const uint2*>(
      dst_layer + static_cast<size_t>(off) * kLatent)[tid];
  const float sf = (tid < kHq8CmprGroups) ? sc : sk;
  uint4* dst = reinterpret_cast<uint4*>(
      reinterpret_cast<half*>(hot_layer_mut(d, layer)) +
      (static_cast<int64_t>(block_id) * bs + off) * kLatent);
  dst[tid] = hq8x8_to_fp16x8(raw, sf);
}


}  // namespace

namespace onecat {
namespace hy41_hq8 {

using onecat::sm70::check_kernel_launch;

OnecatStatus launch_seed(const OnecatHy41HostKvDesc& d, cudaStream_t cu_stream) {
  const int32_t blocks = d.num_layers * d.hot_capacity;
  hy41_host_kv_seed_hq8_kernel<<<blocks, kThreads, 0, cu_stream>>>(d);
  return check_kernel_launch("hy41_host_kv_seed_hq8_kernel");
}

OnecatStatus launch_scatter(const OnecatHy41HostKvDesc& d, int32_t layer,
                            const half* src, const int32_t* slot_mapping,
                            int32_t num_tokens, int32_t allow_hot,
                            cudaStream_t cu_stream) {
  const int32_t blocks = std::min<int32_t>(num_tokens, 65535);
  hy41_host_kv_scatter_hq8_kernel<<<blocks, kThreads, 0, cu_stream>>>(
      d, layer, src, slot_mapping, num_tokens, allow_hot);
  OnecatStatus pst = check_kernel_launch("hy41_host_kv_scatter_hq8_kernel");
  if (pst != ONECAT_OK) return pst;
  if (allow_hot != 0 && d.hot_capacity > 0 && num_tokens > 0) {
    const int32_t tail_blocks =
        std::min<int32_t>(d.hot_capacity, kHotTailBlocksMax);
    const int32_t tail_tokens = tail_blocks * d.block_size;
    const int32_t t_first =
        (num_tokens > tail_tokens) ? (num_tokens - tail_tokens) : 0;
    const int32_t count = num_tokens - t_first;
    const int32_t pblocks = std::min<int32_t>(
        (count + kRowsPerCta - 1) / kRowsPerCta, 65535);
    const int32_t gblocks = pblocks < 1 ? 1 : pblocks;
    const int32_t hblocks = std::min<int32_t>(count, 65535);
    hy41_host_kv_scatter_hq8_claim_kernel<<<gblocks, kGatherThreads, 0,
                                            cu_stream>>>(
        d, layer, slot_mapping, t_first, num_tokens);
    OnecatStatus h1 =
        check_kernel_launch("hy41_host_kv_scatter_hq8_claim_kernel");
    if (h1 != ONECAT_OK) return h1;
    hy41_host_kv_scatter_hq8_tail_kernel<<<hblocks < 1 ? 1 : hblocks, kThreads,
                                           0, cu_stream>>>(
        d, layer, src, slot_mapping, t_first, num_tokens);
    return check_kernel_launch("hy41_host_kv_scatter_hq8_tail_kernel");
  }
  return pst;
}

OnecatStatus launch_gather(const OnecatHy41HostKvDesc& d, int32_t layer,
                           const int32_t* block_table, half* out,
                           int32_t seq_len, int32_t start_pos,
                           cudaStream_t cu_stream) {
  const int32_t out_rows = seq_len - start_pos;
  const int32_t blocks = std::min<int32_t>(out_rows, 65535);
  hy41_host_kv_gather_hq8_kernel<<<blocks, kThreads, 0, cu_stream>>>(
      d, layer, block_table, out, seq_len, start_pos);
  return check_kernel_launch("hy41_host_kv_gather_hq8_kernel");
}

OnecatStatus launch_gather_sparse(const OnecatHy41HostKvDesc& d, int32_t layer,
                                  const int32_t* block_table,
                                  const int32_t* positions, half* out,
                                  int32_t count, cudaStream_t cu_stream) {
  const int32_t blocks = std::min<int32_t>(count, 65535);
  hy41_host_kv_gather_sparse_hq8_kernel<<<blocks, kThreads, 0, cu_stream>>>(
      d, layer, block_table, positions, out, count);
  return check_kernel_launch("hy41_host_kv_gather_sparse_hq8_kernel");
}

OnecatStatus launch_export_page(const OnecatHy41HostKvDesc& d, int32_t block_id,
                                void* dst_host_page, cudaStream_t cu_stream) {
  const int64_t rows64 = static_cast<int64_t>(d.num_layers) *
                         static_cast<int64_t>(d.block_size);
  if (rows64 <= 0 || rows64 > 2147483647LL) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_export_hot_to_hq8_page: grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  hy41_kv_export_hot_to_hq8_page_kernel<<<static_cast<int32_t>(rows64), kThreads,
                                          0, cu_stream>>>(
      d, block_id, static_cast<uint8_t*>(dst_host_page));
  return check_kernel_launch("hy41_kv_export_hot_to_hq8_page_kernel");
}

OnecatStatus launch_import_page(const OnecatHy41HostKvDesc& d, int32_t block_id,
                                const void* src_host_page,
                                cudaStream_t cu_stream) {
  const int64_t rows64 = static_cast<int64_t>(d.num_layers) *
                         static_cast<int64_t>(d.block_size);
  if (rows64 <= 0 || rows64 > 2147483647LL) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_import_hq8_page_to_hot: grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  hy41_kv_import_hq8_page_to_hot_kernel<<<static_cast<int32_t>(rows64), kThreads,
                                          0, cu_stream>>>(
      d, block_id, static_cast<const uint8_t*>(src_host_page));
  return check_kernel_launch("hy41_kv_import_hq8_page_to_hot_kernel");
}

}  // namespace hy41_hq8
}  // namespace onecat
