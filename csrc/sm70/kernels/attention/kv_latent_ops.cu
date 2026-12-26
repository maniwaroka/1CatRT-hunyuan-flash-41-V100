// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 Latent KV Cache (576 FP16 = 512 kv_cmpr + 64 k_pe)
// Scatter / Gather SM70 Kernels. Zero local-memory spill.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kKvRow = 576;              // FP16 elements per row
constexpr int kKvRowBytes = kKvRow * 2;  // 1152 B
constexpr int kKvRowVec = kKvRowBytes / 16;  // 72 uint4 per row

__global__ __launch_bounds__(128, 4) void kv_latent_scatter_kernel(
    const half* __restrict__ src, const int32_t* __restrict__ slot_mapping,
    half* __restrict__ cache, int32_t num_tokens, int32_t num_slots) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t t = static_cast<int32_t>(blockIdx.x); t < num_tokens;
       t += stride) {
    const int32_t slot = __ldg(slot_mapping + t);
    if (slot < 0 || (num_slots > 0 && slot >= num_slots)) continue;
    const uint4* s =
        reinterpret_cast<const uint4*>(src + static_cast<size_t>(t) * kKvRow);
    uint4* d = reinterpret_cast<uint4*>(cache + static_cast<size_t>(slot) * kKvRow);
    if (tid < kKvRowVec) d[tid] = __ldg(s + tid);
  }
}

__global__ __launch_bounds__(128, 4) void kv_latent_gather_kernel(
    const half* __restrict__ cache, const int32_t* __restrict__ block_table,
    half* __restrict__ out, int32_t block_size, int32_t seq_len,
    int32_t start_pos, int32_t num_slots) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_rows = seq_len - start_pos;
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t r = static_cast<int32_t>(blockIdx.x); r < out_rows; r += stride) {
    const int32_t p = start_pos + r;
    const int32_t blk = p / block_size;
    const int32_t off = p - blk * block_size;
    const int32_t phys = __ldg(block_table + blk);
    uint4* d = reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * kKvRow);
    if (tid >= kKvRowVec) continue;
    const int32_t slot = phys * block_size + off;
    if (phys < 0 || slot < 0 || (num_slots > 0 && slot >= num_slots)) {
      d[tid] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4* s =
        reinterpret_cast<const uint4*>(cache + static_cast<size_t>(slot) * kKvRow);
    d[tid] = __ldg(s + tid);
  }
}

__global__ __launch_bounds__(128, 4) void kv_latent_gather_sparse_kernel(
    const half* __restrict__ cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ positions, half* __restrict__ out,
    int32_t count, int32_t block_size, int32_t num_slots) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x);
  for (int32_t j = static_cast<int32_t>(blockIdx.x); j < count; j += stride) {
    uint4* d = reinterpret_cast<uint4*>(out + static_cast<size_t>(j) * kKvRow);
    if (tid >= kKvRowVec) continue;
    const int32_t pos = __ldg(positions + j);
    if (pos < 0) {
      d[tid] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const int32_t blk = pos / block_size;
    const int32_t off = pos - blk * block_size;
    const int32_t phys = __ldg(block_table + blk);
    const int32_t slot = phys * block_size + off;
    if (phys < 0 || slot < 0 || (num_slots > 0 && slot >= num_slots)) {
      d[tid] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4* s =
        reinterpret_cast<const uint4*>(cache + static_cast<size_t>(slot) * kKvRow);
    d[tid] = __ldg(s + tid);
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_hy41_kv_scatter_fp16(const OnecatHy41KvScatterDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_kv_scatter_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_slots < 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_scatter_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->src == nullptr || desc->slot_mapping == nullptr ||
      desc->cache == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_kv_scatter_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "kv_scatter");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t blocks = desc->num_tokens < 65535 ? desc->num_tokens : 65535;
  kv_latent_scatter_kernel<<<blocks, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->src), desc->slot_mapping,
      static_cast<half*>(desc->cache), desc->num_tokens, desc->num_slots);
  return check_kernel_launch("kv_latent_scatter_kernel");
}

OnecatStatus onecat_hy41_kv_gather_fp16(const OnecatHy41KvGatherDesc* desc,
                                        OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_kv_gather_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->block_size <= 0 || desc->seq_len < 0 || desc->start_pos < 0 ||
      desc->num_slots < 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_gather_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->start_pos >= desc->seq_len) return ONECAT_OK;
  if (desc->cache == nullptr || desc->block_table == nullptr ||
      desc->out == nullptr) {
    onecat::detail::set_last_error("onecat_hy41_kv_gather_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "kv_gather");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t out_rows = desc->seq_len - desc->start_pos;
  const int32_t blocks = out_rows < 65535 ? out_rows : 65535;
  kv_latent_gather_kernel<<<blocks, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->cache), desc->block_table,
      static_cast<half*>(desc->out), desc->block_size, desc->seq_len,
      desc->start_pos, desc->num_slots);
  return check_kernel_launch("kv_latent_gather_kernel");
}

OnecatStatus onecat_hy41_kv_gather_sparse_fp16(
    const OnecatHy41KvGatherSparseDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_gather_sparse_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->count < 0 || desc->block_size <= 0 || desc->num_slots < 0) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_gather_sparse_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->count == 0) return ONECAT_OK;
  if (desc->cache == nullptr || desc->block_table == nullptr ||
      desc->positions == nullptr || desc->out == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hy41_kv_gather_sparse_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "kv_gather_sparse");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t blocks = desc->count < 65535 ? desc->count : 65535;
  kv_latent_gather_sparse_kernel<<<blocks, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->cache), desc->block_table,
      desc->positions, static_cast<half*>(desc->out), desc->count,
      desc->block_size, desc->num_slots);
  return check_kernel_launch("kv_latent_gather_sparse_kernel");
}

}  // extern "C"
