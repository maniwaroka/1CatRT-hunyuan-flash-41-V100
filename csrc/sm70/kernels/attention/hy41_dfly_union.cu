// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — DFly target-verify sparse union-index kernel (SM70).
// Single CTA (256 threads) per verify batch (T <= 8): merges T sorted sparse
// selection lists (<= 2048 entries each, -1 padded) into a sorted unique union
// of absolute token positions (deterministic), and maps every valid input
// entry to its index in that union so a compact mask_mode=2 attention call can
// run over only the union keys.
//   sel_idx  [T, sel_stride] ascending, values < 0 padding
//   sel_count[T]             valid entries per row (min with sel_stride)
//   union_pos[u_cap]         output: sorted ascending unique positions
//   row_idx  [T, sel_stride] output: union_pos index per valid sheet entry, -1
//   union_count[1]           output: u (<= T*sel_stride <= 16384)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

#include <atomic>
#include <mutex>

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kUnionThreads = 256;
constexpr int32_t kUnionSentinel = 0x7fffffff;  // > any valid token position
constexpr int kUnionMaxEntries = 16384;         // 8 * 2048
constexpr int kUnionMaxDynamicSmem = kUnionMaxEntries * 4;  // 64 KiB
// Position-range bitset fast path: up to 262144 distinct positions (32 KiB
// bitset + 32 KiB per-word prefix table inside the 64 KiB dynamic buffer).
constexpr int64_t kUnionBitsetMaxRange = 262144;

// Block-wide exclusive prefix sum over the 256 threads; total lands in
// s_warp[8]. Two block barriers: every thread must call it.
__device__ __forceinline__ int32_t union_block_excl_scan(int32_t v,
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

__global__ __launch_bounds__(kUnionThreads, 1) void hy41_dfly_union_kernel(
    const int32_t* __restrict__ sel_idx,
    const int32_t* __restrict__ sel_count, int32_t* __restrict__ union_pos,
    int32_t* __restrict__ row_idx, int32_t* __restrict__ union_count,
    int32_t num_tokens, int32_t sel_stride) {
  extern __shared__ int32_t s_dyn[];
  __shared__ int32_t s_scan[9];
  __shared__ int32_t s_wmin[8];
  __shared__ int32_t s_wmax[8];
  __shared__ int32_t s_min;
  __shared__ int32_t s_max;
  __shared__ int32_t s_ucount;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t m = num_tokens * sel_stride;

  // Pass 0: min/max valid entry (empty -> all row_idx -1, union_count 0).
  int32_t lmin = 0x7fffffff;
  int32_t lmax = -1;
  for (int32_t r = 0; r < num_tokens; ++r) {
    int32_t cnt = __ldg(sel_count + r);
    if (cnt > sel_stride) cnt = sel_stride;
    const int32_t* srow = sel_idx + static_cast<size_t>(r) * sel_stride;
    for (int32_t j = tid; j < cnt; j += kUnionThreads) {
      const int32_t p = __ldg(srow + j);
      if (p >= 0 && p < kUnionSentinel) {
        if (p < lmin) lmin = p;
        if (p > lmax) lmax = p;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int32_t omin = __shfl_xor_sync(0xffffffffu, lmin, off);
    const int32_t omax = __shfl_xor_sync(0xffffffffu, lmax, off);
    if (omin < lmin) lmin = omin;
    if (omax > lmax) lmax = omax;
  }
  if (lane == 0) {
    s_wmin[warp] = lmin;
    s_wmax[warp] = lmax;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t mn = 0x7fffffff;
    int32_t mx = -1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wmin[w] < mn) mn = s_wmin[w];
      if (s_wmax[w] > mx) mx = s_wmax[w];
    }
    s_min = mn;
    s_max = mx;
  }
  __syncthreads();
  const int32_t mn = s_min;
  const int32_t mx = s_max;
  if (mx < 0) {
    if (tid == 0) union_count[0] = 0;
    for (int32_t i = tid; i < m; i += kUnionThreads) row_idx[i] = -1;
    return;
  }
  const int64_t range = static_cast<int64_t>(mx) - mn + 1;

  if (range <= kUnionBitsetMaxRange) {
    // ---- Fast path: shared position bitset (O(N + range/32)) ----
    const int32_t nwords = static_cast<int32_t>((range + 31) >> 5);
    uint32_t* s_bits = reinterpret_cast<uint32_t*>(s_dyn);
    int32_t* s_wpref = s_dyn + nwords;
    for (int32_t w = tid; w < nwords; w += kUnionThreads) s_bits[w] = 0u;
    __syncthreads();
    for (int32_t r = 0; r < num_tokens; ++r) {
      int32_t cnt = __ldg(sel_count + r);
      if (cnt > sel_stride) cnt = sel_stride;
      const int32_t* srow = sel_idx + static_cast<size_t>(r) * sel_stride;
      for (int32_t j = tid; j < cnt; j += kUnionThreads) {
        const int32_t p = __ldg(srow + j);
        if (p >= 0 && p < kUnionSentinel) {
          const int32_t idx = p - mn;
          atomicOr(&s_bits[idx >> 5], 1u << (idx & 31));
        }
      }
    }
    __syncthreads();
    const int32_t chunk = (nwords + kUnionThreads - 1) / kUnionThreads;
    const int32_t wlo = tid * chunk;
    const int32_t whi = min(nwords, wlo + chunk);
    int32_t my_cnt = 0;
    for (int32_t w = wlo; w < whi; ++w) my_cnt += __popc(s_bits[w]);
    const int32_t before = union_block_excl_scan(my_cnt, s_scan);
    const int32_t total = s_scan[8];
    if (tid == 0) {
      union_count[0] = total;
      s_ucount = total;
    }
    int32_t outw = before;
    for (int32_t w = wlo; w < whi; ++w) {
      s_wpref[w] = outw;
      uint32_t bits = s_bits[w];
      while (bits) {
        const int b = __ffs(static_cast<int>(bits)) - 1;
        bits &= bits - 1;
        union_pos[outw++] = mn + (w << 5) + b;
      }
    }
    __syncthreads();
    // O(1) rank lookup per entry from the per-word prefix table + popcount.
    for (int32_t r = 0; r < num_tokens; ++r) {
      int32_t cnt = __ldg(sel_count + r);
      if (cnt > sel_stride) cnt = sel_stride;
      const int32_t* srow = sel_idx + static_cast<size_t>(r) * sel_stride;
      int32_t* orow = row_idx + static_cast<size_t>(r) * sel_stride;
      for (int32_t j = tid; j < sel_stride; j += kUnionThreads) {
        int32_t out = -1;
        if (j < cnt) {
          const int32_t p = __ldg(srow + j);
          if (p >= 0 && p < kUnionSentinel) {
            const int32_t idx = p - mn;
            const int32_t word = idx >> 5;
            const int32_t bit = idx & 31;
            const uint32_t mask = bit == 0 ? 0u : ((1u << bit) - 1u);
            out = s_wpref[word] + __popc(s_bits[word] & mask);
          }
        }
        orow[j] = out;
      }
    }
    return;
  }

  // ---- Fallback for very wide position ranges: bitonic sort + lower_bound --
  int32_t nsort = 256;
  while (nsort < m) nsort <<= 1;
  int32_t* s_keys = s_dyn;
  for (int32_t i = tid; i < nsort; i += kUnionThreads) {
    int32_t val = kUnionSentinel;
    if (i < m) {
      const int32_t r = i / sel_stride;
      const int32_t j = i - r * sel_stride;
      int32_t cnt = __ldg(sel_count + r);
      if (cnt > sel_stride) cnt = sel_stride;
      if (j < cnt) {
        const int32_t p = __ldg(sel_idx + i);
        if (p >= 0 && p < kUnionSentinel) val = p;
      }
    }
    s_keys[i] = val;
  }
  __syncthreads();
  for (int32_t k = 2; k <= nsort; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < nsort; i += kUnionThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_keys[i];
          const int32_t b = s_keys[ixj];
          const bool asc = ((i & k) == 0);
          if (asc ? (a > b) : (a < b)) {
            s_keys[i] = b;
            s_keys[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  const int32_t chunk = nsort / kUnionThreads;
  const int32_t lo = tid * chunk;
  const int32_t hi = lo + chunk;
  int32_t my_u = 0;
  for (int32_t p = lo; p < hi; ++p) {
    const int32_t v = s_keys[p];
    if (v == kUnionSentinel) continue;
    if (p > 0 && v == s_keys[p - 1]) continue;
    ++my_u;
  }
  const int32_t before = union_block_excl_scan(my_u, s_scan);
  const int32_t total = s_scan[8];
  int32_t w = before;
  for (int32_t p = lo; p < hi; ++p) {
    const int32_t v = s_keys[p];
    if (v == kUnionSentinel) continue;
    if (p > 0 && v == s_keys[p - 1]) continue;
    union_pos[w++] = v;
  }
  if (tid == 0) {
    union_count[0] = total;
    s_ucount = total;
  }
  __syncthreads();
  const int32_t u = s_ucount;
  for (int32_t i = tid; i < u; i += kUnionThreads) s_keys[i] = union_pos[i];
  __syncthreads();
  for (int32_t r = 0; r < num_tokens; ++r) {
    int32_t cnt = __ldg(sel_count + r);
    if (cnt > sel_stride) cnt = sel_stride;
    const int32_t* srow = sel_idx + static_cast<size_t>(r) * sel_stride;
    int32_t* orow = row_idx + static_cast<size_t>(r) * sel_stride;
    for (int32_t j = tid; j < sel_stride; j += kUnionThreads) {
      int32_t out = -1;
      if (j < cnt) {
        const int32_t p = __ldg(srow + j);
        if (p >= 0 && p < kUnionSentinel) {
          int32_t a = 0;
          int32_t b = u;
          while (a < b) {
            const int32_t mid = (a + b) >> 1;
            if (s_keys[mid] < p) {
              a = mid + 1;
            } else {
              b = mid;
            }
          }
          if (a < u && s_keys[a] == p) out = a;
        }
      }
      orow[j] = out;
    }
  }
}

std::atomic<uint32_t> g_union_attr_mask{0u};
std::mutex g_union_attr_mutex;

bool ensure_union_smem_attr(int dev) {
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit != 0u && (g_union_attr_mask.load(std::memory_order_acquire) & bit)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(g_union_attr_mutex);
  if (bit != 0u && (g_union_attr_mask.load(std::memory_order_relaxed) & bit)) {
    return true;
  }
  const cudaError_t err = cudaFuncSetAttribute(
      hy41_dfly_union_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      kUnionMaxDynamicSmem);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (bit != 0u) g_union_attr_mask.fetch_or(bit, std::memory_order_release);
  return true;
}

}  // namespace

extern "C" {

OnecatStatus onecat_hy41_dfly_union_indices(
    const OnecatHy41DflyUnionDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_dfly_union_indices: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_tokens > 8 || desc->sel_stride <= 0 ||
      desc->u_cap < 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_dfly_union_indices: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t m64 =
      static_cast<int64_t>(desc->num_tokens) * desc->sel_stride;
  if (m64 > kUnionMaxEntries) {
    onecat::detail::set_last_error(
        "onecat_hy41_dfly_union_indices: num_tokens*sel_stride exceeds 16384");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (static_cast<int64_t>(desc->u_cap) < m64) {
    onecat::detail::set_last_error(
        "onecat_hy41_dfly_union_indices: u_cap smaller than "
        "num_tokens*sel_stride");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->sel_idx == nullptr || desc->sel_count == nullptr ||
      desc->union_pos == nullptr || desc->row_idx == nullptr ||
      desc->union_count == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_dfly_union_indices: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "dfly_union");
  }
  if (!ensure_union_smem_attr(dev)) {
    onecat::detail::set_last_error(
        "onecat_hy41_dfly_union_indices: shared-memory attribute failed");
    return ONECAT_ERR_CUDA;
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  hy41_dfly_union_kernel<<<1, kUnionThreads, kUnionMaxDynamicSmem,
                           cu_stream>>>(
      desc->sel_idx, desc->sel_count, desc->union_pos, desc->row_idx,
      desc->union_count, desc->num_tokens, desc->sel_stride);
  return check_kernel_launch("hy41_dfly_union_kernel");
}

}  // extern "C"
