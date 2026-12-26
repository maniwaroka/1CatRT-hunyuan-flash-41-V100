// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — CTest for the Hy4.1 Active Host KV tier kernels:
//   onecat_hy41_host_kv_{seed,clear_hot,scatter,gather,gather_sparse}
// Covers identity seed, host-authoritative writes, hot-mirror reads, tag invalidation,
// block_table/position resolution, invalid blocks/-1 rows, and hash-collision safety.
#include "onecat/ops.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK_TRUE(cond, msg)                                              \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", msg, __FILE__, __LINE__); \
      return false;                                                        \
    }                                                                      \
  } while (0)
#define CHECK_CUDA(expr)                                                   \
  do {                                                                     \
    cudaError_t e_ = (expr);                                               \
    if (e_ != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] CUDA %s: %s (%s:%d)\n", #expr,          \
                   cudaGetErrorString(e_), __FILE__, __LINE__);            \
      return false;                                                        \
    }                                                                      \
  } while (0)
#define CHECK_OK(expr)                                                     \
  do {                                                                     \
    OnecatStatus s_ = (expr);                                              \
    if (s_ != ONECAT_OK) {                                                 \
      std::fprintf(stderr, "[FAIL] %s: %s (%s:%d)\n", #expr,               \
                   onecat_last_error(), __FILE__, __LINE__);               \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr int kLayers = 42;
constexpr int kLatent = 576;
constexpr int kBlock = 16;
constexpr int kHostPages = 16;
constexpr int kHotCap = 4;
constexpr size_t kRowBytes = kLatent * 2;
constexpr size_t kLayerBlockBytes = kBlock * kRowBytes;  // 18432
constexpr size_t kLayerHostBytes = kHostPages * kLayerBlockBytes;
constexpr size_t kLayerHotBytes = (kHotCap + 1) * kLayerBlockBytes;

struct Tier {
  void* host = nullptr;
  uint64_t* host_ptrs_d = nullptr;
  std::vector<void*> hot;
  uint64_t* hot_ptrs_d = nullptr;
  uint64_t* tags = nullptr;
  OnecatHy41HostKvDesc desc{};

  bool alloc() {
    CHECK_CUDA(cudaHostAlloc(&host, kLayers * kLayerHostBytes,
                             cudaHostAllocMapped | cudaHostAllocPortable));
    std::vector<uint64_t> hp(kLayers), hotp(kLayers);
    for (int li = 0; li < kLayers; ++li) {
      void* p = nullptr;
      CHECK_CUDA(cudaMalloc(&p, kLayerHotBytes));
      CHECK_CUDA(cudaMemset(p, 0, kLayerHotBytes));
      hot.push_back(p);
      hp[li] = reinterpret_cast<uint64_t>(
          static_cast<uint8_t*>(host) + li * kLayerHostBytes);
      hotp[li] = reinterpret_cast<uint64_t>(p);
    }
    CHECK_CUDA(cudaMalloc(&host_ptrs_d, kLayers * 8));
    CHECK_CUDA(cudaMalloc(&hot_ptrs_d, kLayers * 8));
    CHECK_CUDA(cudaMemcpy(host_ptrs_d, hp.data(), kLayers * 8,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hot_ptrs_d, hotp.data(), kLayers * 8,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&tags, kLayers * kHotCap * 8));
    CHECK_CUDA(cudaMemset(tags, 0, kLayers * kHotCap * 8));
    desc.layer_host_ptrs = host_ptrs_d;
    desc.layer_hot_ptrs = hot_ptrs_d;
    desc.hot_tags = tags;
    desc.num_layers = kLayers;
    desc.host_pages = kHostPages;
    desc.hot_capacity = kHotCap;
    desc.block_size = kBlock;
    desc.latent_dim = kLatent;
    return true;
  }
  void release() {
    for (void* p : hot) cudaFree(p);
    cudaFree(host_ptrs_d);
    cudaFree(hot_ptrs_d);
    cudaFree(tags);
    if (host != nullptr) cudaFreeHost(host);
    hot.clear();
    host = nullptr;
  }
  uint16_t* host_row(int li, int vb, int off) const {
    auto* base = static_cast<uint8_t*>(host) + li * kLayerHostBytes;
    return reinterpret_cast<uint16_t*>(base + (vb * kBlock + off) * kRowBytes);
  }
  uint16_t* hot_row(int li, int slot, int off) const {
    auto* base = static_cast<uint8_t*>(hot[li]);
    return reinterpret_cast<uint16_t*>(base + (slot * kBlock + off) * kRowBytes);
  }
};

void fill_row(uint16_t* row, uint32_t seed) {
  for (int i = 0; i < kLatent; ++i) {
    row[i] = static_cast<uint16_t>((seed * 131u + static_cast<uint32_t>(i)) & 0xffffu);
  }
}

bool download_u64(const uint64_t* d, size_t n, std::vector<uint64_t>& out) {
  out.resize(n);
  CHECK_CUDA(cudaMemcpy(out.data(), d, n * 8, cudaMemcpyDeviceToHost));
  return true;
}

bool test_seed_and_identity_gather(const Tier& t) {
  // Fill hot identity slots 0..H-1 with known patterns (via cudaMemcpy: hot rows are
  // device memory), then seed -> host pages.
  std::vector<uint16_t> row(kLatent), got(kLatent);
  for (int li = 0; li < kLayers; ++li) {
    for (int s = 0; s < kHotCap; ++s) {
      for (int off = 0; off < kBlock; ++off) {
        fill_row(row.data(), 1000u * (li + 1) + 100u * s + off);
        CHECK_CUDA(cudaMemcpy(t.hot_row(li, s, off), row.data(), kRowBytes,
                              cudaMemcpyHostToDevice));
      }
    }
  }
  // Mark a bogus tag to verify seed clears the directory.
  uint64_t bogus = 0xdeadbeefu;
  CHECK_CUDA(cudaMemcpy(t.tags, &bogus, 8, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_seed(&t.desc, nullptr));
  std::vector<uint64_t> tags;
  CHECK_TRUE(download_u64(t.tags, kLayers * kHotCap, tags), "tags download");
  for (uint64_t v : tags) CHECK_TRUE(v == 0, "seed clears hot tags");
  // Host pages 0..H-1 must equal the seeded hot rows.
  for (int li = 0; li < kLayers; li += 7) {
    for (int s = 0; s < kHotCap; ++s) {
      for (int off = 0; off < kBlock; ++off) {
        const uint16_t* hr = t.host_row(li, s, off);
        CHECK_CUDA(cudaMemcpy(got.data(), t.hot_row(li, s, off), kRowBytes,
                              cudaMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(hr, got.data(), kRowBytes) == 0,
                   "seed copies hot to host");
      }
    }
  }
  // Gather from host pages 4..6 (not hot) through a virtual block table.
  const int li = 5;
  std::vector<int32_t> bt = {4, 6, -1, 999};
  int32_t* bt_d = nullptr;
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  // Write host-only rows for blocks 4 and 6.
  for (int off = 0; off < kBlock; ++off) {
    fill_row(t.host_row(li, 4, off), 4000u + off);
    fill_row(t.host_row(li, 6, off), 6000u + off);
  }
  // dense gather [start=40, seq_len=80) -> 40 rows: block 2 (off 8..15) from seeded,
  // block 3 (0..15), block 4 (0..15) — but bt row only has 4 entries: use seq 48.
  const int start = 32;
  const int seq = 48;  // rows 32..47: block 2 offsets 0..15 (seeded hot page 2)
  // Re-seed after filling host rows? seed would overwrite pages 0..3 only; block 4/6 unaffected.
  // Instead test gather with bt = {4,6,-1,999}, seq_len 16 -> block 0 -> page 4.
  std::vector<uint16_t> out16(16 * kLatent);
  uint16_t* out_d = nullptr;
  CHECK_CUDA(cudaMalloc(&out_d, out16.size() * 2));
  CHECK_CUDA(cudaMemset(out_d, 0xAA, out16.size() * 2));
  CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, 16, 0, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out16.data(), out_d, out16.size() * 2,
                        cudaMemcpyDeviceToHost));
  for (int off = 0; off < kBlock; ++off) {
    CHECK_TRUE(std::memcmp(&out16[off * kLatent], t.host_row(li, 4, off),
                           kRowBytes) == 0,
               "dense gather host page block 4");
  }
  // Sparse gather: positions {5, 16+3, 32+7, -1, 8, 48+2} -> rows 0/1/4 from valid
  // blocks 4/6/4, while -1 / bt[2]=-1 / bt[3]=999 are zeroed.
  std::vector<int32_t> pos = {5, 19, 39, -1, 8, 50};
  int32_t* pos_d = nullptr;
  CHECK_CUDA(cudaMalloc(&pos_d, pos.size() * 4));
  CHECK_CUDA(cudaMemcpy(pos_d, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t> sout(pos.size() * kLatent);
  CHECK_CUDA(cudaMemset(out_d, 0x11, sout.size() * 2));
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, pos_d, out_d,
                                             static_cast<int32_t>(pos.size()),
                                             nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(sout.data(), out_d, sout.size() * 2,
                        cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(&sout[0], t.host_row(li, 4, 5), kRowBytes) == 0,
             "sparse gather row 5");
  CHECK_TRUE(std::memcmp(&sout[1 * kLatent], t.host_row(li, 6, 3), kRowBytes) == 0,
             "sparse gather row 19");
  CHECK_TRUE(std::memcmp(&sout[4 * kLatent], t.host_row(li, 4, 8), kRowBytes) == 0,
             "sparse gather row 8");
  for (int j : {2, 3, 5}) {
    bool zero = true;
    for (int i = 0; i < kLatent; ++i) zero &= sout[j * kLatent + i] == 0;
    CHECK_TRUE(zero, "sparse gather invalid row zero-filled");
  }
  cudaFree(bt_d);
  cudaFree(pos_d);
  cudaFree(out_d);
  return true;
}

bool test_overflow_scatter_hot_and_invalidation(const Tier& t) {
  const int li = 11;
  const size_t nbytes = 2 * kRowBytes;
  // src device rows [2, 576] with distinct patterns.
  std::vector<uint16_t> src(2 * kLatent);
  fill_row(&src[0], 777u);
  fill_row(&src[kLatent], 888u);
  uint16_t* src_d = nullptr;
  CHECK_CUDA(cudaMalloc(&src_d, nbytes));
  CHECK_CUDA(cudaMemcpy(src_d, src.data(), nbytes, cudaMemcpyHostToDevice));
  // Scatter single token allow_hot=1 to block 10 off=0 -> starts hot block (slot hash).
  int32_t slot = 10 * kBlock + 0;
  int32_t* sm_d = nullptr;
  CHECK_CUDA(cudaMalloc(&sm_d, 4));
  CHECK_CUDA(cudaMemcpy(sm_d, &slot, 4, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, li, src_d, sm_d, 1, 1, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  // Host page 10 off 0 equals src.
  CHECK_TRUE(std::memcmp(t.host_row(li, 10, 0), &src[0], kRowBytes) == 0,
             "overflow scatter writes host page");
  // Gather block 10 via a 10-block-strided block table (block index 10) -> hot mirror.
  std::vector<int32_t> bt(11, -1);
  bt[10] = 10;
  int32_t* bt_d = nullptr;
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t> out(kLatent);
  uint16_t* out_d = nullptr;
  CHECK_CUDA(cudaMalloc(&out_d, kRowBytes));
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, sm_d, out_d, 1,
                                             nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(out.data(), &src[0], kRowBytes) == 0,
             "hot mirror gather matches");
  // Corrupt host page row; a hot-hit gather must still return the hot mirror value.
  fill_row(t.host_row(li, 10, 0), 1u);
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, sm_d, out_d, 1,
                                             nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(out.data(), &src[0], kRowBytes) == 0,
             "single-token scatter created hot mirror hit");
  // Multi-token scatter (allow_hot=0) clears the block's hot tag and writes host only.
  int32_t slot2 = 10 * kBlock + 1;
  int32_t* sm2_d = nullptr;
  CHECK_CUDA(cudaMalloc(&sm2_d, 4));
  CHECK_CUDA(cudaMemcpy(sm2_d, &slot2, 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t> src2(kLatent);
  fill_row(&src2[0], 999u);
  CHECK_CUDA(cudaMemcpy(src_d, src2.data(), kRowBytes, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, li, src_d, sm2_d, 1, 0, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  // Corrupt the hot slot's row 1 to prove the gather now falls back to host.
  // Gather position 1 (off=1) should read host (src2), not hot garbage.
  int32_t pos1 = 10 * kBlock + 1;
  int32_t* p1_d = nullptr;
  CHECK_CUDA(cudaMalloc(&p1_d, 4));
  CHECK_CUDA(cudaMemcpy(p1_d, &pos1, 4, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, p1_d, out_d, 1,
                                             nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(out.data(), &src2[0], kRowBytes) == 0,
             "multi-token scatter invalidates hot tag, host fallback");
  // Clear hot and confirm host read for row 0 too (page corrupted to pattern 1).
  CHECK_OK(onecat_hy41_host_kv_clear_hot(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, sm_d, out_d, 1,
                                             nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
  uint16_t expect0[kLatent];
  fill_row(expect0, 1u);
  CHECK_TRUE(std::memcmp(out.data(), expect0, kRowBytes) == 0,
             "clear_hot forces host read");
  cudaFree(src_d);
  cudaFree(sm_d);
  cudaFree(sm2_d);
  cudaFree(p1_d);
  cudaFree(bt_d);
  cudaFree(out_d);
  return true;
}

bool test_multi_token_hot_tail(const Tier& t) {
  const int li = 13;
  const int nrows = 80;
  std::vector<uint16_t> src(nrows * kLatent);
  for (int r = 0; r < nrows; ++r) fill_row(&src[r * kLatent], 9000u + r);
  uint16_t* src_d = nullptr;
  CHECK_CUDA(cudaMalloc(&src_d, src.size() * 2));
  CHECK_CUDA(cudaMemcpy(src_d, src.data(), src.size() * 2,
                        cudaMemcpyHostToDevice));
  std::vector<int32_t> slots(nrows), bt(16, -1);
  for (int i = 0; i < 16; ++i) bt[i] = i;
  for (int r = 0; r < nrows; ++r) slots[r] = r;  // blocks 0..4
  int32_t *slots_d = nullptr, *bt_d = nullptr;
  CHECK_CUDA(cudaMalloc(&slots_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMemcpy(slots_d, slots.data(), nrows * 4,
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4,
                        cudaMemcpyHostToDevice));
  // Multi-token write with allow_hot=1: tail = 4*16 = 64 tokens (blocks 1..4);
  // block 0 tokens are outside the tail and must stay Host-only.
  CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, li, src_d, slots_d, nrows, 1,
                                       nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<int32_t> pos(nrows);
  for (int r = 0; r < nrows; ++r) pos[r] = r;
  int32_t* pos_d = nullptr;
  CHECK_CUDA(cudaMalloc(&pos_d, nrows * 4));
  CHECK_CUDA(cudaMemcpy(pos_d, pos.data(), nrows * 4,
                        cudaMemcpyHostToDevice));
  std::vector<uint16_t> out(nrows * kLatent);
  uint16_t* out_d = nullptr;
  CHECK_CUDA(cudaMalloc(&out_d, out.size() * 2));
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, pos_d, out_d,
                                             nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2,
                        cudaMemcpyDeviceToHost));
  for (int r = 0; r < nrows; ++r) {
    CHECK_TRUE(std::memcmp(&out[r * kLatent], &src[r * kLatent], kRowBytes) == 0,
               "multi-token hot tail rows match");
  }
  std::vector<uint64_t> tags;
  CHECK_TRUE(download_u64(t.tags, kLayers * kHotCap, tags), "tags download");
  for (int vb = 1; vb <= 4; ++vb) {
    const int hs = (vb * 2654435761u) % kHotCap;
    CHECK_TRUE(tags[li * kHotCap + hs] == static_cast<uint64_t>(vb + 1),
               "tail block promoted to hot tag");
  }
  // Blocks 0 and 4 map to the same hot slot (vb mod 4): a mixed multi-token
  // scatter covering both must leave both blocks correct (one hot, one Host).
  {
    const int lj = 14;
    const int n2 = 32;
    std::vector<uint16_t> src2(n2 * kLatent);
    for (int r = 0; r < n2; ++r) fill_row(&src2[r * kLatent], 14000u + r);
    uint16_t* s2_d = nullptr;
    CHECK_CUDA(cudaMalloc(&s2_d, src2.size() * 2));
    CHECK_CUDA(cudaMemcpy(s2_d, src2.data(), src2.size() * 2,
                          cudaMemcpyHostToDevice));
    std::vector<int32_t> sl2(n2), bt2(5, -1);
    for (int i = 0; i < 5; ++i) bt2[i] = i;
    for (int r = 0; r < n2; ++r)
      sl2[r] = (r < 16) ? r : (4 * 16 + (r - 16));
    int32_t *sl2_d = nullptr, *bt2_d = nullptr;
    CHECK_CUDA(cudaMalloc(&sl2_d, n2 * 4));
    CHECK_CUDA(cudaMalloc(&bt2_d, bt2.size() * 4));
    CHECK_CUDA(cudaMemcpy(sl2_d, sl2.data(), n2 * 4,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(bt2_d, bt2.data(), bt2.size() * 4,
                          cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, lj, s2_d, sl2_d, n2, 1,
                                         nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> o2(n2 * kLatent);
    uint16_t* o2_d = nullptr;
    CHECK_CUDA(cudaMalloc(&o2_d, o2.size() * 2));
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, lj, bt2_d, sl2_d,
                                               o2_d, n2, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(o2.data(), o2_d, o2.size() * 2,
                          cudaMemcpyDeviceToHost));
    for (int r = 0; r < n2; ++r) {
      CHECK_TRUE(std::memcmp(&o2[r * kLatent], &src2[r * kLatent],
                             kRowBytes) == 0,
                 "colliding blocks both correct");
    }
    cudaFree(s2_d);
    cudaFree(o2_d);
    cudaFree(sl2_d);
    cudaFree(bt2_d);
  }
  cudaFree(src_d);
  cudaFree(slots_d);
  cudaFree(bt_d);
  cudaFree(pos_d);
  cudaFree(out_d);
  return true;
}


// ============================================================================
// FP8 E4M3 Host-KV tests (kv_fp8=1): 576 B rows, 9,216 B layer blocks,
// 387,072 B 42-layer prefix pages; hot layers stay FP16.
// ============================================================================
constexpr size_t kFp8RowBytes = kLatent;                 // 576
constexpr size_t kFp8LayerBlockBytes = kBlock * kFp8RowBytes;  // 9,216
constexpr size_t kFp8LayerHostBytes = kHostPages * kFp8LayerBlockBytes;
constexpr size_t kFp8PageBytes = static_cast<size_t>(kLayers) * kBlock * kFp8RowBytes; // 42*16*576
// 387,072 = 42 layers * block16 * 576 B
static_assert(kLayers * kBlock * kFp8RowBytes == 387072u, "FP8 page size");

// Independent software reference: FP16 bits -> float.
static float ref_half_to_float(uint16_t hb) {
  const int sign = (hb >> 15) & 1;
  const int exp = (hb >> 10) & 0x1f;
  const int mant = hb & 0x3ff;
  float v;
  if (exp == 0) {
    v = std::ldexp(static_cast<float>(mant), -24);
  } else if (exp == 31) {
    v = mant ? NAN : INFINITY;
  } else {
    v = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f, exp - 15);
  }
  return sign ? -v : v;
}

// Reference FP16 -> E4M3FN encode: clamp +-448, RNE (normal+subnormal), NaN inf.
static uint8_t ref_fp16_to_fp8(uint16_t hb) {
  const uint8_t sign = (hb & 0x8000u) ? 0x80u : 0u;
  const uint16_t mag = hb & 0x7fffu;
  if (mag > 0x7c00u) return static_cast<uint8_t>(sign | 0x7fu);
  if (mag == 0x7c00u) return static_cast<uint8_t>(sign | 0x7eu);
  const float f = ref_half_to_float(hb);
  float a = std::fabs(f);
  if (a > 448.0f) a = 448.0f;
  if (a == 0.0f) return sign;
  if (a < 0.015625f) {
    const long q = std::lrint(a * 512.0f);
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  int e = 0;
  (void)std::frexp(a, &e);
  --e;  // floor(log2(a))
  const long q = std::lrint(std::ldexp(a, 3 - e));
  int m = static_cast<int>(q) - 8;
  if (m >= 8) {
    m = 0;
    ++e;
  }
  int E = e + 7;
  if (E > 15) return static_cast<uint8_t>(sign | 0x7eu);
  if (E == 15 && m > 6) m = 6;
  return static_cast<uint8_t>(sign | static_cast<uint8_t>((E << 3) | m));
}

// Independent software reference: E4M3FN byte -> FP16 bits (exact; NaN->FP16 NaN).
static uint16_t ref_fp8_to_fp16(uint8_t b) {
  const uint16_t sign = (b & 0x80u) ? 0x8000u : 0u;
  const int E = (b >> 3) & 0xf;
  const int M = b & 7;
  if (E == 15 && M == 7) return static_cast<uint16_t>(sign | 0x7e00u);
  if (E == 0 && M == 0) return sign;
  float v;
  if (E == 0) {
    v = std::ldexp(static_cast<float>(M), -9);
  } else {
    v = (1.0f + static_cast<float>(M) / 8.0f) *
        std::ldexp(1.0f, E - 7);
  }
  int e = 0;
  const float m = std::frexp(v, &e);  // v = m * 2^e, m in [0.5,1)
  const int E16 = e - 1 + 15;
  int M16 = static_cast<int>(std::lrint((m * 2.0f - 1.0f) * 1024.0f));
  if (M16 == 1024) {
    M16 = 0;
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(E16) << 10) |
                               static_cast<uint16_t>(M16));
}

struct Fp8Tier {
  void* host = nullptr;
  uint64_t* host_ptrs_d = nullptr;
  std::vector<void*> hot;
  uint64_t* hot_ptrs_d = nullptr;
  uint64_t* tags = nullptr;
  OnecatHy41HostKvDesc desc{};

  bool alloc() {
    CHECK_CUDA(cudaHostAlloc(&host, kLayers * kFp8LayerHostBytes,
                             cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(host, 0, kLayers * kFp8LayerHostBytes);
    std::vector<uint64_t> hp(kLayers), hotp(kLayers);
    for (int li = 0; li < kLayers; ++li) {
      void* p = nullptr;
      CHECK_CUDA(cudaMalloc(&p, kLayerHotBytes));
      CHECK_CUDA(cudaMemset(p, 0, kLayerHotBytes));
      hot.push_back(p);
      hp[li] = reinterpret_cast<uint64_t>(
          static_cast<uint8_t*>(host) + li * kFp8LayerHostBytes);
      hotp[li] = reinterpret_cast<uint64_t>(p);
    }
    CHECK_CUDA(cudaMalloc(&host_ptrs_d, kLayers * 8));
    CHECK_CUDA(cudaMalloc(&hot_ptrs_d, kLayers * 8));
    CHECK_CUDA(cudaMemcpy(host_ptrs_d, hp.data(), kLayers * 8,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hot_ptrs_d, hotp.data(), kLayers * 8,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&tags, kLayers * kHotCap * 8));
    CHECK_CUDA(cudaMemset(tags, 0, kLayers * kHotCap * 8));
    desc.layer_host_ptrs = host_ptrs_d;
    desc.layer_hot_ptrs = hot_ptrs_d;
    desc.hot_tags = tags;
    desc.num_layers = kLayers;
    desc.host_pages = kHostPages;
    desc.hot_capacity = kHotCap;
    desc.block_size = kBlock;
    desc.latent_dim = kLatent;
    desc.kv_fp8 = 1;
    return true;
  }
  void release() {
    for (void* p : hot) cudaFree(p);
    cudaFree(host_ptrs_d);
    cudaFree(hot_ptrs_d);
    cudaFree(tags);
    if (host != nullptr) cudaFreeHost(host);
    hot.clear();
    host = nullptr;
  }
  uint8_t* host_fp8_row(int li, int vb, int off) const {
    auto* base = static_cast<uint8_t*>(host) + li * kFp8LayerHostBytes;
    return base + (vb * kBlock + off) * kFp8RowBytes;
  }
  uint16_t* hot_row(int li, int slot, int off) const {
    auto* base = static_cast<uint8_t*>(hot[li]);
    return reinterpret_cast<uint16_t*>(base + (slot * kBlock + off) * kRowBytes);
  }
};

// Deterministic finite FP16 bit pattern (avoids NaN/inf unless requested).
static uint16_t test_half_bits(uint32_t seed, int i) {
  uint16_t hb = static_cast<uint16_t>((seed * 131u + static_cast<uint32_t>(i) * 17u + 3u) & 0xffffu);
  // Keep values in a broad finite range by clearing exponent-31 patterns.
  if ((hb & 0x7c00u) == 0x7c00u) hb ^= 0x4000u;
  return hb;
}

bool test_fp8_reference_and_seed() {
  // Curated torch-verified FP16 bits -> E4M3FN byte pairs (clamp/RNE/subnormal/NaN/inf).
  struct Pair { uint16_t h; uint8_t b; };
  const Pair table[] = {
      {0x0000u, 0x00u}, {0x8000u, 0x80u}, {0x3c00u, 0x38u}, {0xbc00u, 0xb8u},
      {0x5f00u, 0x7eu}, {0x5f40u, 0x7eu}, {0x5f80u, 0x7eu}, {0x5fd0u, 0x7eu},
      {0x7c00u, 0x7eu}, {0xfc00u, 0xfeu}, {0x7e00u, 0x7fu}, {0xfe00u, 0xffu},
      {0x2400u, 0x08u}, {0x2300u, 0x07u}, {0x1800u, 0x01u}, {0x1400u, 0x00u},
      {0x1e00u, 0x03u}, {0x2380u, 0x08u}, {0x3c40u, 0x38u}, {0x3cc0u, 0x3au},
      {0x3d40u, 0x3au}, {0xdf00u, 0xfeu}, {0x9800u, 0x81u}, {0x9400u, 0x80u},
  };
  for (const auto& p : table) {
    CHECK_TRUE(ref_fp16_to_fp8(p.h) == p.b, "reference FP8 encode table");
  }
  // Reference decode sanity for representative bytes.
  CHECK_TRUE(ref_fp8_to_fp16(0x00u) == 0x0000u, "ref decode +0");
  CHECK_TRUE(ref_fp8_to_fp16(0x80u) == 0x8000u, "ref decode -0");
  CHECK_TRUE(ref_fp8_to_fp16(0x38u) == 0x3c00u, "ref decode 1.0");
  CHECK_TRUE(ref_fp8_to_fp16(0x7eu) == 0x5f00u, "ref decode 448");
  CHECK_TRUE(ref_fp8_to_fp16(0x08u) == 0x2400u, "ref decode min normal");
  CHECK_TRUE(ref_fp8_to_fp16(0x01u) == 0x1800u, "ref decode min subnormal");
  CHECK_TRUE(ref_fp8_to_fp16(0x07u) == 0x2300u, "ref decode max subnormal");
  CHECK_TRUE(ref_fp8_to_fp16(0xfEu) == 0xdf00u, "ref decode -448");

  Fp8Tier t;
  if (!t.alloc()) return false;
  // Fill hot identity blocks 0..hotcap-1 with deterministic patterns (row0 of
  // layer0 slot0 starts with the curated table values).
  for (int li = 0; li < kLayers; ++li) {
    for (int slot = 0; slot < kHotCap; ++slot) {
      for (int off = 0; off < kBlock; ++off) {
        uint16_t row[kLatent];
        for (int i = 0; i < kLatent; ++i) {
          if (li == 0 && slot == 0 && off == 0 && i < static_cast<int>(sizeof(table) / sizeof(table[0]))) {
            row[i] = table[i].h;
          } else {
            row[i] = test_half_bits(static_cast<uint32_t>(li * 1000 + slot * 100 + off), i);
          }
        }
        CHECK_CUDA(cudaMemcpy(t.hot_row(li, slot, off), row, kRowBytes,
                              cudaMemcpyHostToDevice));
      }
    }
  }
  // Bogus tag must be cleared by seed.
  const uint64_t bogus = 0xdeadbeefu;
  CHECK_CUDA(cudaMemcpy(t.tags, &bogus, 8, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_seed(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint64_t> tags(kLayers * kHotCap);
  CHECK_CUDA(cudaMemcpy(tags.data(), t.tags, tags.size() * 8,
                        cudaMemcpyDeviceToHost));
  for (uint64_t v : tags) CHECK_TRUE(v == 0, "FP8 seed clears tags");
  // Every host FP8 byte must match the reference quantizer of the hot FP16 row.
  size_t bad = 0;
  for (int li = 0; li < kLayers; ++li) {
    for (int slot = 0; slot < kHotCap; ++slot) {
      for (int off = 0; off < kBlock; ++off) {
        const uint16_t* hr = t.hot_row(li, slot, off);
        uint16_t hrow[kLatent];
        CHECK_CUDA(cudaMemcpy(hrow, hr, kRowBytes, cudaMemcpyDeviceToHost));
        const uint8_t* fp8 = t.host_fp8_row(li, slot, off);
        for (int i = 0; i < kLatent; ++i) {
          if (fp8[i] != ref_fp16_to_fp8(hrow[i])) ++bad;
        }
      }
    }
  }
  CHECK_TRUE(bad == 0, "FP8 seed host bytes match reference quantizer");
  // Seeded hot rows must also have been rewritten with dequant(quant(FP16)) so
  // Hot and Host reads can never disagree once FP8 overflow is active.
  size_t hot_bad = 0;
  for (int li = 0; li < kLayers; ++li) {
    for (int slot = 0; slot < kHotCap; ++slot) {
      for (int off = 0; off < kBlock; ++off) {
        uint16_t hrow[kLatent];
        CHECK_CUDA(cudaMemcpy(hrow, t.hot_row(li, slot, off), kRowBytes,
                              cudaMemcpyDeviceToHost));
        for (int i = 0; i < kLatent; ++i) {
          uint16_t orig;
          if (li == 0 && slot == 0 && off == 0 &&
              i < static_cast<int>(sizeof(table) / sizeof(table[0]))) {
            orig = table[i].h;
          } else {
            orig = test_half_bits(static_cast<uint32_t>(li * 1000 + slot * 100 + off), i);
          }
          const uint16_t exp =
              ref_fp8_to_fp16(ref_fp16_to_fp8(orig));
          if (hrow[i] != exp) ++hot_bad;
        }
      }
    }
  }
  CHECK_TRUE(hot_bad == 0, "FP8 seed rewrote hot rows to FP8-dequantized FP16");

  // Host-only gather through identity block table: dequantized FP16 must match
  // reference decode of the FP8 page (all layers checked sparse/dense).
  int32_t* bt_d = nullptr;
  int32_t* pos_d = nullptr;
  uint16_t* out_d = nullptr;
  const int nrows = kHotCap * kBlock;
  std::vector<int32_t> bt(kHostPages), pos(nrows);
  for (int i = 0; i < kHostPages; ++i) bt[i] = i;
  for (int i = 0; i < nrows; ++i) pos[i] = i;
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&pos_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&out_d, static_cast<size_t>(nrows) * kLatent * 2));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(pos_d, pos.data(), nrows * 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t> out(static_cast<size_t>(nrows) * kLatent);
  for (int li : {0, 5, 13, 41}) {
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2,
                          cudaMemcpyDeviceToHost));
    for (int r = 0; r < nrows; ++r) {
      const uint8_t* fp8 = t.host_fp8_row(li, r / kBlock, r % kBlock);
      for (int i = 0; i < kLatent; ++i) {
        if (out[static_cast<size_t>(r) * kLatent + i] != ref_fp8_to_fp16(fp8[i])) {
          std::fprintf(stderr, "[FAIL] FP8 seed gather li=%d row=%d i=%d\n", li, r, i);
          t.release();
          return false;
        }
      }
    }
  }
  // L3-like determinism after seed: hot-retained gather (tags manually set for
  // seeded blocks 0..3 of layer0) must be bitwise identical to host-only gather.
  {
    const int li = 0;
    std::vector<uint16_t> g_hot(static_cast<size_t>(nrows) * kLatent);
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(g_hot.data(), out_d, g_hot.size() * 2, cudaMemcpyDeviceToHost));
    // Host-only gather (tags currently clear from seed).
    std::vector<uint16_t> g_host = g_hot;
    CHECK_OK(onecat_hy41_host_kv_clear_hot(&t.desc, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(g_host.data(), out_d, g_host.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(g_host.data(), g_hot.data(), g_hot.size() * 2) == 0,
               "seed hot gather == host gather bitwise");
    // Program hot tags for seeded blocks 0..3 and gather via hot path.
    std::vector<uint64_t> mytags(kLayers * kHotCap, 0);
    for (int vb = 0; vb < kHotCap; ++vb) {
      const int hs = static_cast<int>((static_cast<uint32_t>(vb) * 2654435761u) % kHotCap);
      mytags[li * kHotCap + hs] = static_cast<uint64_t>(vb + 1);
    }
    CHECK_CUDA(cudaMemcpy(t.tags, mytags.data(), mytags.size() * 8, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> g_hot2(static_cast<size_t>(nrows) * kLatent);
    CHECK_CUDA(cudaMemcpy(g_hot2.data(), out_d, g_hot2.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(g_hot2.data(), g_host.data(), g_host.size() * 2) == 0,
               "seed hot-retained gather == host-only gather bitwise");
    std::vector<uint64_t> zero_tags(kLayers * kHotCap, 0);
    CHECK_CUDA(cudaMemcpy(t.tags, zero_tags.data(), zero_tags.size() * 8, cudaMemcpyHostToDevice));
  }

  // Raw FP8 pages (all 256 byte values incl NaN) -> dequant reference, sparse.
  for (int li : {3, 9}) {
    for (int vb = 4; vb < 7; ++vb) {
      for (int off = 0; off < kBlock; ++off) {
        uint8_t* dst = t.host_fp8_row(li, vb, off);
        for (int i = 0; i < kLatent; ++i)
          dst[i] = static_cast<uint8_t>((vb * kBlock + off) * 37 + i);
      }
    }
  }
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 3, bt_d, pos_d, out_d,
                                             nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2, cudaMemcpyDeviceToHost));
  // pos covers rows of blocks 0..3; construct a fresh sparse list for blocks 4..6.
  {
    std::vector<int32_t> p2;
    for (int i = 4 * kBlock; i < 7 * kBlock; ++i) p2.push_back(i);
    int32_t* p2d = nullptr;
    CHECK_CUDA(cudaMalloc(&p2d, p2.size() * 4));
    CHECK_CUDA(cudaMemcpy(p2d, p2.data(), p2.size() * 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 3, bt_d, p2d, out_d,
                                               static_cast<int32_t>(p2.size()), nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> o2(p2.size() * kLatent);
    CHECK_CUDA(cudaMemcpy(o2.data(), out_d, o2.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < p2.size(); ++j) {
      const int32_t p = p2[j];
      const uint8_t* fp8 = t.host_fp8_row(3, p / kBlock, p % kBlock);
      for (int i = 0; i < kLatent; ++i) {
        if (o2[j * kLatent + i] != ref_fp8_to_fp16(fp8[i])) {
          std::fprintf(stderr, "[FAIL] FP8 raw-page sparse decode j=%zu i=%d\n", j, i);
          t.release();
          return false;
        }
      }
    }
    cudaFree(p2d);
  }
  cudaFree(bt_d);
  cudaFree(pos_d);
  cudaFree(out_d);
  t.release();
  std::printf("[PASS] FP8 reference/seed/dequant gather OK\n");
  return true;
}

bool test_fp8_scatter_gather_and_hot_tail() {
  Fp8Tier t;
  if (!t.alloc()) return false;
  CHECK_OK(onecat_hy41_host_kv_clear_hot(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());

  const int nrows = 80;  // blocks 0..4; tail=64 tokens -> blocks 1..4 hot
  std::vector<uint16_t> src(static_cast<size_t>(nrows) * kLatent);
  for (int r = 0; r < nrows; ++r) {
    for (int i = 0; i < kLatent; ++i) {
      // Use varied small FP16 values so FP8 rounding is lossy and observable.
      uint16_t hb = test_half_bits(5000u + static_cast<uint32_t>(r), i);
      // Restrict magnitude to ~[-8,8] via exponent masking for clean distinctions.
      const float f = ref_half_to_float(hb);
      (void)f;
      src[static_cast<size_t>(r) * kLatent + i] = hb;
    }
  }
  uint16_t* src_d = nullptr;
  int32_t* slots_d = nullptr;
  int32_t* bt_d = nullptr;
  int32_t* pos_d = nullptr;
  uint16_t* out_d = nullptr;
  std::vector<int32_t> slots(nrows), bt(kHostPages), pos(nrows);
  for (int i = 0; i < nrows; ++i) {
    slots[i] = i;
    pos[i] = i;
  }
  for (int i = 0; i < kHostPages; ++i) bt[i] = i;
  CHECK_CUDA(cudaMalloc(&src_d, src.size() * 2));
  CHECK_CUDA(cudaMalloc(&slots_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&pos_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&out_d, static_cast<size_t>(nrows) * kLatent * 2));
  CHECK_CUDA(cudaMemcpy(src_d, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(slots_d, slots.data(), nrows * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(pos_d, pos.data(), nrows * 4, cudaMemcpyHostToDevice));

  // 1) Multi-token allow_hot=1: tail rows are exact FP16 in hot; non-tail (block 0)
  //    and every authoritative host page are FP8-quantized.
  CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 7, src_d, slots_d, nrows, 1, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  // Host FP8 pages match reference for all rows.
  for (int r = 0; r < nrows; ++r) {
    const uint8_t* fp8 = t.host_fp8_row(7, r / kBlock, r % kBlock);
    for (int i = 0; i < kLatent; ++i) {
      CHECK_TRUE(fp8[i] == ref_fp16_to_fp8(src[static_cast<size_t>(r) * kLatent + i]),
                 "FP8 scatter host page bytes match reference");
    }
  }
  // Tags: blocks 1..4 promoted (4 blocks, distinct slots for hotcap4), block0 not.
  std::vector<uint64_t> tags(kLayers * kHotCap);
  CHECK_CUDA(cudaMemcpy(tags.data(), t.tags, tags.size() * 8, cudaMemcpyDeviceToHost));
  for (int vb = 1; vb <= 4; ++vb) {
    const int hs = static_cast<int>((static_cast<uint32_t>(vb) * 2654435761u) % kHotCap);
    CHECK_TRUE(tags[7 * kHotCap + hs] == static_cast<uint64_t>(vb + 1),
               "FP8 tail block tag promoted");
  }
  CHECK_TRUE(tags[7 * kHotCap + 0] != 1u, "FP8 non-tail block0 not tagged");
  // Gather: blocks 1..4 hot-hit exact FP16 source; block0 host FP8 -> dequant.
  std::vector<uint16_t> out(static_cast<size_t>(nrows) * kLatent);
  std::vector<uint16_t> out_hot(static_cast<size_t>(nrows) * kLatent);
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos_d, out_d,
                                             nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2, cudaMemcpyDeviceToHost));
  out_hot = out;
  for (int r = 0; r < nrows; ++r) {
    for (int i = 0; i < kLatent; ++i) {
      const uint16_t hb = src[static_cast<size_t>(r) * kLatent + i];
      // FP8 mode: Hot mirror always holds dequant(quant(row)), same as Host.
      const uint16_t exp = ref_fp8_to_fp16(ref_fp16_to_fp8(hb));
      if (out[static_cast<size_t>(r) * kLatent + i] != exp) {
        std::fprintf(stderr, "[FAIL] FP8 allow_hot gather r=%d i=%d got=%04x exp=%04x\n",
                     r, i, out[static_cast<size_t>(r) * kLatent + i], exp);
        return false;
      }
    }
  }
  // Corrupt host pages of hot blocks 1..4: hot-hit rows 16..79 must stay equal to
  // the FP8-dequantized values cached in the hot mirror (not to corrupted host).
  for (int r = kBlock; r < nrows; ++r) {
    uint8_t* fp8 = t.host_fp8_row(7, r / kBlock, r % kBlock);
    std::memset(fp8, 0x7e, kFp8RowBytes);
  }
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos_d, out_d,
                                             nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = kBlock; r < nrows; ++r) {
    for (int i = 0; i < kLatent; ++i) {
      const uint16_t exp =
          ref_fp8_to_fp16(ref_fp16_to_fp8(src[static_cast<size_t>(r) * kLatent + i]));
      CHECK_TRUE(out[static_cast<size_t>(r) * kLatent + i] == exp,
                 "FP8 hot-hit remains dequantized value despite corrupted host");
    }
  }
  // L3-like cold vs restart determinism: restore authoritative Host FP8 pages,
  // clear hot tags (L3 restart), gather host-only and compare bitwise to out_hot.
  for (int r = 0; r < nrows; ++r) {
    uint8_t* fp8 = t.host_fp8_row(7, r / kBlock, r % kBlock);
    for (int i = 0; i < kLatent; ++i)
      fp8[i] = ref_fp16_to_fp8(src[static_cast<size_t>(r) * kLatent + i]);
  }
  CHECK_OK(onecat_hy41_host_kv_clear_hot(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos_d, out_d,
                                             nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(out.data(), out_hot.data(), out.size() * 2) == 0,
             "FP8 L3-like cold/hot-restart gather bitwise identical");
  for (int r = 0; r < nrows; ++r) {
    for (int i = 0; i < kLatent; ++i) {
      const uint16_t exp =
          ref_fp8_to_fp16(ref_fp16_to_fp8(src[static_cast<size_t>(r) * kLatent + i]));
      CHECK_TRUE(out[static_cast<size_t>(r) * kLatent + i] == exp,
                 "FP8 cold-restart host-only read is dequantized FP8");
    }
  }
  // 2) Multi-token allow_hot=0: overwrite rows 0..7 of block1 -> host-only, tag cleared.
  std::vector<uint16_t> src2(8 * kLatent);
  for (int r = 0; r < 8; ++r)
    for (int i = 0; i < kLatent; ++i)
      src2[r * kLatent + i] = test_half_bits(9000u + static_cast<uint32_t>(r), i);
  std::vector<int32_t> slots2(8);
  for (int r = 0; r < 8; ++r) slots2[r] = kBlock + r;  // block1 off0..7
  uint16_t* src2_d = nullptr;
  int32_t* slots2_d = nullptr;
  CHECK_CUDA(cudaMalloc(&src2_d, src2.size() * 2));
  CHECK_CUDA(cudaMalloc(&slots2_d, 8 * 4));
  CHECK_CUDA(cudaMemcpy(src2_d, src2.data(), src2.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(slots2_d, slots2.data(), 8 * 4, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 7, src2_d, slots2_d, 8, 0, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<int32_t> pos2(8);
  for (int r = 0; r < 8; ++r) pos2[r] = kBlock + r;
  int32_t* pos2_d = nullptr;
  CHECK_CUDA(cudaMalloc(&pos2_d, 8 * 4));
  CHECK_CUDA(cudaMemcpy(pos2_d, pos2.data(), 8 * 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t> out2(8 * kLatent);
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos2_d, out_d, 8, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out2.data(), out_d, out2.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = 0; r < 8; ++r) {
    for (int i = 0; i < kLatent; ++i) {
      const uint16_t exp =
          ref_fp8_to_fp16(ref_fp16_to_fp8(src2[r * kLatent + i]));
      CHECK_TRUE(out2[r * kLatent + i] == exp,
                 "FP8 allow_hot=0 invalidates hot and reads host dequant");
    }
  }
  cudaFree(src2_d);
  cudaFree(slots2_d);
  cudaFree(pos2_d);

  // 3) Single-token allow_hot=1: hot exact, corrupt host, then allow_hot=0 overwrite.
  {
    const int slot = 2 * kBlock + 0;  // block2 off0
    std::vector<uint16_t> s1(kLatent);
    for (int i = 0; i < kLatent; ++i) s1[i] = test_half_bits(12000u, i);
    uint16_t* s1_d = nullptr;
    int32_t* sl1_d = nullptr;
    CHECK_CUDA(cudaMalloc(&s1_d, kRowBytes));
    CHECK_CUDA(cudaMalloc(&sl1_d, 4));
    CHECK_CUDA(cudaMemcpy(s1_d, s1.data(), kRowBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sl1_d, &slot, 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 8, s1_d, sl1_d, 1, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t pos3 = slot;
    int32_t* pos3_d = nullptr;
    CHECK_CUDA(cudaMalloc(&pos3_d, 4));
    CHECK_CUDA(cudaMemcpy(pos3_d, &pos3, 4, cudaMemcpyHostToDevice));
    uint16_t got[kLatent];
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 8, bt_d, pos3_d, out_d, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> s1_deq(kLatent);
    for (int i = 0; i < kLatent; ++i)
      s1_deq[i] = ref_fp8_to_fp16(ref_fp16_to_fp8(s1[i]));
    CHECK_CUDA(cudaMemcpy(got, out_d, kRowBytes, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got, s1_deq.data(), kRowBytes) == 0,
               "FP8 single-token hot row is FP8-dequantized");
    std::memset(t.host_fp8_row(8, 2, 0), 0x11, kFp8RowBytes);
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 8, bt_d, pos3_d, out_d, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got, out_d, kRowBytes, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got, s1_deq.data(), kRowBytes) == 0,
               "FP8 single-token hot hit ignores corrupted host");
    // New host-only write overwrites row and invalidates tag -> dequant of new source.
    std::vector<uint16_t> s2(kLatent);
    for (int i = 0; i < kLatent; ++i) s2[i] = test_half_bits(13000u, i);
    CHECK_CUDA(cudaMemcpy(s1_d, s2.data(), kRowBytes, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 8, s1_d, sl1_d, 1, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 8, bt_d, pos3_d, out_d, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got, out_d, kRowBytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < kLatent; ++i) {
      CHECK_TRUE(got[i] == ref_fp8_to_fp16(ref_fp16_to_fp8(s2[i])),
                 "FP8 allow_hot=0 single-token overwrite dequant");
    }
    cudaFree(s1_d);
    cudaFree(sl1_d);
    cudaFree(pos3_d);
  }

  // 4) Hot-slot collision: blocks 0 and 4 share slot0; both tail, one winner hot exact,
  //    loser host-dequant; both authoritative host pages correct.
  {
    const int lc = 9;
    const int n2 = 32;
    std::vector<uint16_t> s2(static_cast<size_t>(n2) * kLatent);
    for (int r = 0; r < n2; ++r)
      for (int i = 0; i < kLatent; ++i)
        s2[static_cast<size_t>(r) * kLatent + i] = test_half_bits(15000u + static_cast<uint32_t>(r), i);
    std::vector<int32_t> sl(n2);
    for (int r = 0; r < n2; ++r) sl[r] = (r < kBlock) ? r : (4 * kBlock + (r - kBlock));
    uint16_t* s2_d = nullptr;
    int32_t* sl_d = nullptr;
    CHECK_CUDA(cudaMalloc(&s2_d, s2.size() * 2));
    CHECK_CUDA(cudaMalloc(&sl_d, n2 * 4));
    CHECK_CUDA(cudaMemcpy(s2_d, s2.data(), s2.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sl_d, sl.data(), n2 * 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, lc, s2_d, sl_d, n2, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(tags.data(), t.tags, tags.size() * 8, cudaMemcpyDeviceToHost));
    const int owner = static_cast<int>(tags[lc * kHotCap + 0]) - 1;  // vb or -1/0
    CHECK_TRUE(owner == 0 || owner == 4, "FP8 collision tag owner is block0 or block4");
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, lc, bt_d, sl_d, out_d, n2, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> o2(static_cast<size_t>(n2) * kLatent);
    CHECK_CUDA(cudaMemcpy(o2.data(), out_d, o2.size() * 2, cudaMemcpyDeviceToHost));
    for (int r = 0; r < n2; ++r) {
      const int vb = (r < kBlock) ? 0 : 4;
      (void)vb;
      for (int i = 0; i < kLatent; ++i) {
        const uint16_t hb = s2[static_cast<size_t>(r) * kLatent + i];
        // Both winner (hot) and loser (host) must expose dequant(quant(hb)).
        const uint16_t exp = ref_fp8_to_fp16(ref_fp16_to_fp8(hb));
        if (o2[static_cast<size_t>(r) * kLatent + i] != exp) {
          std::fprintf(stderr, "[FAIL] FP8 collision owner=%d vb=%d r=%d i=%d\n", owner, vb, r, i);
          return false;
        }
      }
    }
    cudaFree(s2_d);
    cudaFree(sl_d);
  }
  cudaFree(src_d);
  cudaFree(slots_d);
  cudaFree(bt_d);
  cudaFree(pos_d);
  cudaFree(out_d);
  t.release();
  std::printf("[PASS] FP8 scatter/gather/hot-tail/collision OK\n");
  return true;
}

bool test_fp8_fast_page_export_import() {
  Fp8Tier t;
  if (!t.alloc()) return false;
  const int block_id = 1;
  const size_t block_layer_halfs = static_cast<size_t>(kBlock) * kLatent;
  // Source FP16 blocks for all 42 layers (contiguous per layer hot block).
  std::vector<uint16_t> src(static_cast<size_t>(kLayers) * block_layer_halfs);
  for (int li = 0; li < kLayers; ++li)
    for (int off = 0; off < kBlock; ++off)
      for (int i = 0; i < kLatent; ++i)
        src[(static_cast<size_t>(li) * kBlock + off) * kLatent + i] =
            test_half_bits(static_cast<uint32_t>(li * 1000 + block_id * 100 + off), i);
  for (int li = 0; li < kLayers; ++li) {
    uint16_t* dst = t.hot_row(li, block_id, 0);
    CHECK_CUDA(cudaMemcpy(dst, &src[static_cast<size_t>(li) * block_layer_halfs],
                          block_layer_halfs * 2, cudaMemcpyHostToDevice));
  }
  void* page = nullptr;
  void* page2 = nullptr;
  CHECK_CUDA(cudaHostAlloc(&page, kFp8PageBytes,
                           cudaHostAllocMapped | cudaHostAllocPortable));
  CHECK_CUDA(cudaHostAlloc(&page2, kFp8PageBytes,
                           cudaHostAllocMapped | cudaHostAllocPortable));
  std::memset(page, 0xAA, kFp8PageBytes);
  std::memset(page2, 0x55, kFp8PageBytes);
  // Export hot FP16 block -> FP8 page.
  CHECK_OK(onecat_hy41_kv_export_hot_to_fp8_page(&t.desc, block_id, page, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  const uint8_t* pg = static_cast<const uint8_t*>(page);
  size_t bad = 0;
  for (int li = 0; li < kLayers; ++li) {
    for (int off = 0; off < kBlock; ++off) {
      for (int i = 0; i < kLatent; ++i) {
        const uint16_t hb = src[(static_cast<size_t>(li) * kBlock + off) * kLatent + i];
        const uint8_t exp = ref_fp16_to_fp8(hb);
        const size_t idx = ((static_cast<size_t>(li) * kBlock + off) * kLatent) + i;
        if (pg[idx] != exp) ++bad;
      }
    }
  }
  CHECK_TRUE(bad == 0, "FP8 page export bytes match reference [layer][block][576]");
  // Zero hot block, import page back, verify exact dequant of page bytes.
  for (int li = 0; li < kLayers; ++li) {
    uint16_t* dst = t.hot_row(li, block_id, 0);
    CHECK_CUDA(cudaMemset(dst, 0, block_layer_halfs * 2));
  }
  CHECK_OK(onecat_hy41_kv_import_fp8_page_to_hot(&t.desc, page, block_id, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  for (int li = 0; li < kLayers; ++li) {
    std::vector<uint16_t> got(block_layer_halfs);
    CHECK_CUDA(cudaMemcpy(got.data(), t.hot_row(li, block_id, 0),
                          block_layer_halfs * 2, cudaMemcpyDeviceToHost));
    for (int off = 0; off < kBlock; ++off) {
      for (int i = 0; i < kLatent; ++i) {
        const size_t h = (static_cast<size_t>(off) * kLatent) + i;
        const size_t b = (static_cast<size_t>(li) * kBlock * kLatent) + h;
        const uint16_t exp = ref_fp8_to_fp16(pg[b]);
        if (got[h] != exp) {
          std::fprintf(stderr, "[FAIL] FP8 page import li=%d off=%d i=%d\n", li, off, i);
          return false;
        }
      }
    }
  }
  // Roundtrip: export again -> identical page bytes.
  CHECK_OK(onecat_hy41_kv_export_hot_to_fp8_page(&t.desc, block_id, page2, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_TRUE(std::memcmp(page, page2, kFp8PageBytes) == 0,
             "FP8 page export/import/export roundtrip identical");
  // Block id at upper bound (hot_capacity dummy slot) and validation errors.
  CHECK_OK(onecat_hy41_kv_export_hot_to_fp8_page(&t.desc, kHotCap, page2, nullptr));
  CHECK_OK(onecat_hy41_kv_import_fp8_page_to_hot(&t.desc, page2, kHotCap, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_fp8_page(&t.desc, kHotCap + 1, page2, nullptr) !=
                 ONECAT_OK,
             "FP8 export rejects out-of-range block_id");
  CHECK_TRUE(onecat_hy41_kv_import_fp8_page_to_hot(&t.desc, nullptr, block_id, nullptr) !=
                 ONECAT_OK,
             "FP8 import rejects null host page");
  OnecatHy41HostKvDesc bad_desc = t.desc;
  bad_desc.kv_fp8 = 0;
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_fp8_page(&bad_desc, block_id, page2, nullptr) !=
                 ONECAT_OK,
             "FP8 export rejects kv_fp8=0 desc");
  cudaFreeHost(page);
  cudaFreeHost(page2);
  t.release();
  std::printf("[PASS] FP8 fast-path page export/import roundtrip OK (page=%zu B)\n",
              kFp8PageBytes);
  return true;
}

bool test_fp8_all() {
  bool ok = true;
  ok = test_fp8_reference_and_seed() && ok;
  ok = test_fp8_scatter_gather_and_hot_tail() && ok;
  ok = test_fp8_fast_page_export_import() && ok;
  return ok;
}


// ============================================================================
// HQ8-like-A Host-KV tests (kv_hq8=1): per token cmpr512 + kpe64 symmetric int8
// [-127,127] + 2 FP16 scales (max_abs/127 per part, F16-rounded, no WHT).
// Layer block: [codes block*576 int8][scales block*2 fp16] = block*580 B (9,280);
// 42-layer page = 389,760 B; hot layers stay FP16 and always hold dequantized
// values when kv_hq8=1 (cold vs L3-restart determinism).
// ============================================================================
constexpr size_t kHq8BlockBytes = kBlock * (kLatent + 4);          // 9,280
constexpr size_t kHq8LayerHostBytes = kHostPages * kHq8BlockBytes;  // 148,480
constexpr size_t kHq8PageBytes = static_cast<size_t>(kLayers) * kHq8BlockBytes;  // 389,760
static_assert(kHq8BlockBytes == 9280u, "HQ8 layer block bytes");
static_assert(kHq8PageBytes == 389760u, "HQ8 42-layer page bytes");

// Independent reference FP32 -> FP16 RNE (handles subnormals/clamp).
static uint16_t hq8_ref_f32_to_f16(float f) {
  uint32_t fb = 0;
  std::memcpy(&fb, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((fb >> 16) & 0x8000u);
  const uint32_t mag = fb & 0x7fffffffu;
  if (mag == 0u) return sign;
  const float a = std::fabs(f);
  if (std::isnan(a)) return static_cast<uint16_t>(sign | 0x7e00u);
  if (a >= 65520.0f) return static_cast<uint16_t>(sign | 0x7c00u);
  if (a < 6.103515625e-5f) {  // FP16 subnormal range
    const long q = std::lrint(static_cast<double>(a) * 16777216.0);
    if (q >= 1024) return static_cast<uint16_t>(sign | 0x0400u);
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
  }
  int e = 0;
  const double m = std::frexp(static_cast<double>(a), &e);  // a = m*2^e, m in [0.5,1)
  int E = e + 14;
  long M = std::lrint((m * 2.0 - 1.0) * 1024.0);
  if (M == 1024) {
    M = 0;
    ++E;
  }
  if (E >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | static_cast<uint16_t>((E << 10) | M));
}

// Reference HQ8 encoder for one token row: codes[576], scales (sc, sk), deq[576]
// = half(float(q)*scale_f) with FP16-rounded scale in FP32.
// Edge rule: if FP16(scale) underflows to 0 (or max_abs<=0), store scale=0,
// codes=0 and dequant=+0.
static uint8_t hq8_ref_code(int q) {
  return static_cast<uint8_t>(static_cast<int8_t>(q));
}

static void hq8_ref_encode_row(const uint16_t* row, uint8_t* codes,
                               uint16_t& sc, uint16_t& sk, uint16_t* deq) {
  float maxs[2] = {0.0f, 0.0f};
  for (int i = 0; i < kLatent; ++i) {
    const int p = (i < 512) ? 0 : 1;
    const float f = std::fabs(ref_half_to_float(row[i]));
    if (f > maxs[p]) maxs[p] = f;
  }
  uint16_t scale_h[2] = {0u, 0u};
  for (int p = 0; p < 2; ++p) {
    if (maxs[p] > 0.0f) scale_h[p] = hq8_ref_f32_to_f16(maxs[p] / 127.0f);
  }
  const float sf[2] = {ref_half_to_float(scale_h[0]),
                       ref_half_to_float(scale_h[1])};
  sc = scale_h[0];
  sk = scale_h[1];
  for (int i = 0; i < kLatent; ++i) {
    const int p = (i < 512) ? 0 : 1;
    int q = 0;
    if (sf[p] > 0.0f) {
      const long r = std::lrint(ref_half_to_float(row[i]) / sf[p]);
      q = static_cast<int>(r);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
    }
    codes[i] = hq8_ref_code(q);
    deq[i] = hq8_ref_f32_to_f16(static_cast<float>(q) * sf[p]);
  }
}

static void hq8_ref_decode_row(const uint8_t* codes, uint16_t sc, uint16_t sk,
                               uint16_t* deq) {
  const float sf[2] = {ref_half_to_float(sc), ref_half_to_float(sk)};
  for (int i = 0; i < kLatent; ++i) {
    const int p = (i < 512) ? 0 : 1;
    const int8_t q = static_cast<int8_t>(codes[i]);
    deq[i] = hq8_ref_f32_to_f16(static_cast<float>(q) * sf[p]);
  }
}

struct Hq8Tier {
  void* host = nullptr;
  uint64_t* host_ptrs_d = nullptr;
  std::vector<void*> hot;
  uint64_t* hot_ptrs_d = nullptr;
  uint64_t* tags = nullptr;
  OnecatHy41HostKvDesc desc{};

  bool alloc() {
    CHECK_CUDA(cudaHostAlloc(&host, kLayers * kHq8LayerHostBytes,
                             cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(host, 0, kLayers * kHq8LayerHostBytes);
    std::vector<uint64_t> hp(kLayers), hotp(kLayers);
    for (int li = 0; li < kLayers; ++li) {
      void* p = nullptr;
      CHECK_CUDA(cudaMalloc(&p, kLayerHotBytes));
      CHECK_CUDA(cudaMemset(p, 0, kLayerHotBytes));
      hot.push_back(p);
      hp[li] = reinterpret_cast<uint64_t>(
          static_cast<uint8_t*>(host) + li * kHq8LayerHostBytes);
      hotp[li] = reinterpret_cast<uint64_t>(p);
    }
    CHECK_CUDA(cudaMalloc(&host_ptrs_d, kLayers * 8));
    CHECK_CUDA(cudaMalloc(&hot_ptrs_d, kLayers * 8));
    CHECK_CUDA(cudaMemcpy(host_ptrs_d, hp.data(), kLayers * 8,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(hot_ptrs_d, hotp.data(), kLayers * 8,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&tags, kLayers * kHotCap * 8));
    CHECK_CUDA(cudaMemset(tags, 0, kLayers * kHotCap * 8));
    desc.layer_host_ptrs = host_ptrs_d;
    desc.layer_hot_ptrs = hot_ptrs_d;
    desc.hot_tags = tags;
    desc.num_layers = kLayers;
    desc.host_pages = kHostPages;
    desc.hot_capacity = kHotCap;
    desc.block_size = kBlock;
    desc.latent_dim = kLatent;
    desc.kv_fp8 = 0;
    desc.kv_hq8 = 1;
    return true;
  }
  void release() {
    for (void* p : hot) cudaFree(p);
    cudaFree(host_ptrs_d);
    cudaFree(hot_ptrs_d);
    cudaFree(tags);
    if (host != nullptr) cudaFreeHost(host);
    hot.clear();
    host = nullptr;
  }
  uint8_t* host_block(int li, int vb) const {
    auto* base = static_cast<uint8_t*>(host) + li * kHq8LayerHostBytes;
    return base + vb * kHq8BlockBytes;
  }
  uint8_t* host_codes(int li, int vb, int off) const {
    return host_block(li, vb) + off * kLatent;
  }
  uint32_t* host_scale_word(int li, int vb, int off) const {
    return reinterpret_cast<uint32_t*>(host_block(li, vb) + kBlock * kLatent) + off;
  }
  uint16_t* hot_row(int li, int slot, int off) const {
    auto* base = static_cast<uint8_t*>(hot[li]);
    return reinterpret_cast<uint16_t*>(base + (slot * kBlock + off) * kRowBytes);
  }
};

// Deterministic token rows; special edge rows live in layer0 slot0 offsets 0..7.
static uint16_t hq8_fbits(float v) { return hq8_ref_f32_to_f16(v); }

static void hq8_make_special_row(int off, uint16_t* row) {
  for (int i = 0; i < kLatent; ++i) row[i] = 0x0000u;
  switch (off) {
    case 0:  // all zeros
      break;
    case 1:  // cmpr all +0, kpe max 63.5 (scale 0.5 exact after F16 round)
      for (int i = 512; i < kLatent; ++i)
        row[i] = ((i & 1) ? 0x8000u : 0x0000u) |
                 hq8_fbits(((i - 512) % 7 == 0) ? 63.5f : static_cast<float>((i % 17) - 8) * 0.25f);
      break;
    case 2:  // cmpr ±127 scale=1.0, kpe -0.0 only (all-zero part -> scale0)
      for (int i = 0; i < 512; ++i)
        row[i] = hq8_fbits((i % 5 == 0) ? -127.0f : ((i % 3 == 0) ? 127.0f : static_cast<float>((i % 9) - 4)));
      for (int i = 512; i < kLatent; ++i) row[i] = 0x8000u;
      break;
    case 3:  // negative-heavy + fractional values
      for (int i = 0; i < 512; ++i)
        row[i] = hq8_fbits(-100.0f + static_cast<float>((i * 7) % 401) * -0.5f);
      for (int i = 512; i < kLatent; ++i)
        row[i] = hq8_fbits(-31.75f + static_cast<float>(i - 512) * 0.5f);
      break;
    case 4:  // tiny FP16 subnormals: scale underflows F16 -> 0 / codes 0
      for (int i = 0; i < kLatent; ++i)
        row[i] = ((i & 1) ? 0x8001u : 0x0001u);  // +-2^-24
      break;
    case 5:  // tiny but representable subnormal scale (~1.9e-6)
      for (int i = 0; i < kLatent; ++i)
        row[i] = ((i & 1) ? 0x8800u : 0x0800u);  // +-2^-12
      break;
    case 6:  // normal rounding ties in both parts
      for (int i = 0; i < 512; ++i)
        row[i] = hq8_fbits(static_cast<float>((i % 41) - 20) + ((i & 1) ? 0.5f : 0.0f));
      for (int i = 512; i < kLatent; ++i)
        row[i] = hq8_fbits(static_cast<float>((i % 9) - 4) + 0.5f);
      break;
    case 7:  // max_abs near FP16 max but dequant-safe (64992 = 511.75*127)
      for (int i = 0; i < 512; ++i)
        row[i] = hq8_fbits((i % 3 == 0) ? -64992.0f
                           : ((i % 3 == 1) ? 64992.0f : static_cast<float>(i % 97)));
      for (int i = 512; i < kLatent; ++i)
        row[i] = hq8_fbits((i & 1) ? -64992.0f : 64992.0f);
      break;
    default:  // mixed large/small magnitudes
      for (int i = 0; i < kLatent; ++i)
        row[i] = test_half_bits(7000u + static_cast<uint32_t>(off), i);
      break;
  }
}

// Bounded deterministic HQ8 row values (|v| <= ~4000) used by idempotence tests so
// quantized dequant stays finite in FP16 (127*scale <= 65504).
static uint16_t hq8_bounded_half(float rowscale, uint32_t seed, int i) {
  const float base = (static_cast<float>((seed * 131u + static_cast<uint32_t>(i) * 17u) % 2001u) - 1000.0f) * 0.5f;
  return hq8_ref_f32_to_f16(base * rowscale);
}

static void hq8_make_row(int li, int slot, int off, uint16_t* row) {
  if (li == 0 && slot == 0 && off < 8) {
    hq8_make_special_row(off, row);
  } else {
    for (int i = 0; i < kLatent; ++i)
      row[i] = test_half_bits(static_cast<uint32_t>(li * 1000 + slot * 100 + off), i);
  }
}

bool test_hq8_reference_and_seed() {
  Hq8Tier t;
  if (!t.alloc()) return false;
  const int rows_per_layer = kHotCap * kBlock;
  std::vector<uint16_t> orig(static_cast<size_t>(kLayers) * rows_per_layer * kLatent);
  for (int li = 0; li < kLayers; ++li)
    for (int slot = 0; slot < kHotCap; ++slot)
      for (int off = 0; off < kBlock; ++off) {
        const int r = slot * kBlock + off;
        uint16_t* dst = &orig[(static_cast<size_t>(li) * rows_per_layer + r) * kLatent];
        hq8_make_row(li, slot, off, dst);
        CHECK_CUDA(cudaMemcpy(t.hot_row(li, slot, off), dst, kRowBytes,
                              cudaMemcpyHostToDevice));
      }
  const uint64_t bogus = 0xdeadbeefu;
  CHECK_CUDA(cudaMemcpy(t.tags, &bogus, 8, cudaMemcpyHostToDevice));
  CHECK_OK(onecat_hy41_host_kv_seed(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint64_t> tags(kLayers * kHotCap);
  CHECK_CUDA(cudaMemcpy(tags.data(), t.tags, tags.size() * 8, cudaMemcpyDeviceToHost));
  for (uint64_t v : tags) CHECK_TRUE(v == 0, "HQ8 seed clears tags");

  int code_bad = 0, scale_bad = 0, hot_bad = 0;
  std::vector<uint8_t> codes(kLatent);
  std::vector<uint16_t> deq(kLatent);
  std::vector<uint16_t> hotrow(kLatent);
  for (int li = 0; li < kLayers; ++li) {
    for (int slot = 0; slot < kHotCap; ++slot) {
      for (int off = 0; off < kBlock; ++off) {
        const int r = slot * kBlock + off;
        const uint16_t* src = &orig[(static_cast<size_t>(li) * rows_per_layer + r) * kLatent];
        uint16_t sc = 0, sk = 0;
        hq8_ref_encode_row(src, codes.data(), sc, sk, deq.data());
        const uint8_t* hc = t.host_codes(li, slot, off);
        const uint32_t sw = *t.host_scale_word(li, slot, off);
        const uint16_t got_sc = static_cast<uint16_t>(sw & 0xffffu);
        const uint16_t got_sk = static_cast<uint16_t>(sw >> 16);
        if (got_sc != sc || got_sk != sk) ++scale_bad;
        uint8_t got[576];
        CHECK_CUDA(cudaMemcpy(got, hc, kLatent, cudaMemcpyDeviceToHost));
        for (int i = 0; i < kLatent; ++i)
          if (got[i] != codes[i]) ++code_bad;
        CHECK_CUDA(cudaMemcpy(hotrow.data(), t.hot_row(li, slot, off), kRowBytes,
                              cudaMemcpyDeviceToHost));
        for (int i = 0; i < kLatent; ++i)
          if (hotrow[i] != deq[i]) ++hot_bad;
      }
    }
  }
  CHECK_TRUE(code_bad == 0, "HQ8 seed codes match reference");
  CHECK_TRUE(scale_bad == 0, "HQ8 seed scales match reference");
  CHECK_TRUE(hot_bad == 0, "HQ8 seed rewrites hot rows to dequant(quant) reference");

  // Host-only gather dense through identity block table must match reference dequant.
  const int nrows = rows_per_layer;
  int32_t* bt_d = nullptr;
  int32_t* pos_d = nullptr;
  uint16_t* out_d = nullptr;
  std::vector<int32_t> bt(kHostPages), pos(nrows);
  for (int i = 0; i < kHostPages; ++i) bt[i] = i;
  for (int i = 0; i < nrows; ++i) pos[i] = i;
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&pos_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&out_d, static_cast<size_t>(nrows) * kLatent * 2));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(pos_d, pos.data(), nrows * 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t> out(static_cast<size_t>(nrows) * kLatent);
  for (int li : {0, 5, 13, 41}) {
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2, cudaMemcpyDeviceToHost));
    for (int r = 0; r < nrows; ++r) {
      const int slot = r / kBlock, off = r % kBlock;
      uint16_t sc = 0, sk = 0;
      hq8_ref_encode_row(&orig[(static_cast<size_t>(li) * rows_per_layer + r) * kLatent],
                         codes.data(), sc, sk, deq.data());
      for (int i = 0; i < kLatent; ++i)
        if (out[static_cast<size_t>(r) * kLatent + i] != deq[i]) {
          std::fprintf(stderr, "[FAIL] HQ8 seed gather li=%d r=%d i=%d got=%04x exp=%04x\n",
                       li, r, i, out[static_cast<size_t>(r) * kLatent + i], deq[i]);
          return false;
        }
    }
  }
  // Raw HQ8 block decode (all int8 patterns, varied positive scales incl subnormal/zero).
  {
    const int li = 3;
    const uint16_t scale_vals[5] = {0x0000u, 0x0001u, 0x2400u, 0x3800u, 0x3c00u};
    for (int vb = 4; vb < 7; ++vb) {
      for (int off = 0; off < kBlock; ++off) {
        uint8_t* hc = t.host_codes(li, vb, off);
        for (int i = 0; i < kLatent; ++i)
          hc[i] = static_cast<uint8_t>((vb * 131 + off * 17 + i) & 0xff);
        const uint16_t sc = scale_vals[(vb + off) % 5];
        const uint16_t sk = scale_vals[(vb + off * 3) % 5];
        *t.host_scale_word(li, vb, off) =
            static_cast<uint32_t>(sc) | (static_cast<uint32_t>(sk) << 16);
      }
    }
    std::vector<int32_t> p2;
    for (int i = 4 * kBlock; i < 7 * kBlock; ++i) p2.push_back(i);
    int32_t* p2d = nullptr;
    CHECK_CUDA(cudaMalloc(&p2d, p2.size() * 4));
    CHECK_CUDA(cudaMemcpy(p2d, p2.data(), p2.size() * 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, li, bt_d, p2d, out_d,
                                               static_cast<int32_t>(p2.size()), nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> o2(p2.size() * kLatent);
    CHECK_CUDA(cudaMemcpy(o2.data(), out_d, o2.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < p2.size(); ++j) {
      const int p = p2[j], vb = p / kBlock, off = p % kBlock;
      const uint8_t* hc = t.host_codes(li, vb, off);
      const uint32_t sw = *t.host_scale_word(li, vb, off);
      hq8_ref_decode_row(hc, static_cast<uint16_t>(sw & 0xffffu),
                         static_cast<uint16_t>(sw >> 16), deq.data());
      for (int i = 0; i < kLatent; ++i)
        if (o2[j * kLatent + i] != deq[i]) {
          std::fprintf(stderr, "[FAIL] HQ8 raw decode j=%zu vb=%d off=%d i=%d got=%04x exp=%04x\n",
                       j, vb, off, i, o2[j * kLatent + i], deq[i]);
          return false;
        }
    }
    cudaFree(p2d);
  }
  // L3-like determinism after seed: hot-retained vs host-only gather bitwise equal.
  {
    const int li = 0;
    std::vector<uint16_t> g_hot(static_cast<size_t>(nrows) * kLatent);
    std::vector<uint16_t> g_host(static_cast<size_t>(nrows) * kLatent);
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(g_host.data(), out_d, g_host.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<uint64_t> mytags(kLayers * kHotCap, 0);
    for (int vb = 0; vb < kHotCap; ++vb) {
      const int hs = static_cast<int>((static_cast<uint32_t>(vb) * 2654435761u) % kHotCap);
      mytags[li * kHotCap + hs] = static_cast<uint64_t>(vb + 1);
    }
    CHECK_CUDA(cudaMemcpy(t.tags, mytags.data(), mytags.size() * 8, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_gather(&t.desc, li, bt_d, out_d, nrows, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(g_hot.data(), out_d, g_hot.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(g_hot.data(), g_host.data(), g_host.size() * 2) == 0,
               "HQ8 seed hot-retained gather == host-only gather bitwise");
    std::vector<uint64_t> zero_tags(kLayers * kHotCap, 0);
    CHECK_CUDA(cudaMemcpy(t.tags, zero_tags.data(), zero_tags.size() * 8, cudaMemcpyHostToDevice));
  }
  cudaFree(bt_d);
  cudaFree(pos_d);
  cudaFree(out_d);
  t.release();
  std::printf("[PASS] HQ8 reference/seed/dequant gather OK\n");
  return true;
}

bool test_hq8_scatter_gather_and_hot_tail() {
  Hq8Tier t;
  if (!t.alloc()) return false;
  CHECK_OK(onecat_hy41_host_kv_clear_hot(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  const int nrows = 80;  // blocks 0..4; tail 64 tokens -> blocks 1..4 hot
  std::vector<uint16_t> src(static_cast<size_t>(nrows) * kLatent);
  for (int r = 0; r < nrows; ++r) {
    if (r < 8) {
      hq8_make_special_row(r, &src[static_cast<size_t>(r) * kLatent]);
    } else {
      for (int i = 0; i < kLatent; ++i)
        src[static_cast<size_t>(r) * kLatent + i] = test_half_bits(5000u + static_cast<uint32_t>(r), i);
    }
  }
  std::vector<uint8_t> ref_codes(static_cast<size_t>(nrows) * kLatent);
  std::vector<uint16_t> ref_deq(static_cast<size_t>(nrows) * kLatent);
  std::vector<uint16_t> ref_sc(nrows), ref_sk(nrows);
  for (int r = 0; r < nrows; ++r)
    hq8_ref_encode_row(&src[static_cast<size_t>(r) * kLatent],
                       &ref_codes[static_cast<size_t>(r) * kLatent],
                       ref_sc[r], ref_sk[r],
                       &ref_deq[static_cast<size_t>(r) * kLatent]);
  uint16_t* src_d = nullptr;
  int32_t *slots_d = nullptr, *bt_d = nullptr, *pos_d = nullptr;
  uint16_t* out_d = nullptr;
  std::vector<int32_t> slots(nrows), bt(kHostPages), pos(nrows);
  for (int i = 0; i < nrows; ++i) { slots[i] = i; pos[i] = i; }
  for (int i = 0; i < kHostPages; ++i) bt[i] = i;
  CHECK_CUDA(cudaMalloc(&src_d, src.size() * 2));
  CHECK_CUDA(cudaMalloc(&slots_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&bt_d, bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&pos_d, nrows * 4));
  CHECK_CUDA(cudaMalloc(&out_d, static_cast<size_t>(nrows) * kLatent * 2));
  CHECK_CUDA(cudaMemcpy(src_d, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(slots_d, slots.data(), nrows * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(bt_d, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(pos_d, pos.data(), nrows * 4, cudaMemcpyHostToDevice));

  CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 7, src_d, slots_d, nrows, 1, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  // Host codes/scales exact vs reference for every row.
  for (int r = 0; r < nrows; ++r) {
    const int vb = r / kBlock, off = r % kBlock;
    uint8_t got[576];
    CHECK_CUDA(cudaMemcpy(got, t.host_codes(7, vb, off), kLatent, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got, &ref_codes[static_cast<size_t>(r) * kLatent], kLatent) == 0,
               "HQ8 scatter host codes match reference");
    const uint32_t sw = *t.host_scale_word(7, vb, off);
    CHECK_TRUE(static_cast<uint16_t>(sw & 0xffffu) == ref_sc[r] &&
                   static_cast<uint16_t>(sw >> 16) == ref_sk[r],
               "HQ8 scatter host scales match reference");
  }
  std::vector<uint64_t> tags(kLayers * kHotCap);
  CHECK_CUDA(cudaMemcpy(tags.data(), t.tags, tags.size() * 8, cudaMemcpyDeviceToHost));
  for (int vb = 1; vb <= 4; ++vb) {
    const int hs = static_cast<int>((static_cast<uint32_t>(vb) * 2654435761u) % kHotCap);
    CHECK_TRUE(tags[7 * kHotCap + hs] == static_cast<uint64_t>(vb + 1),
               "HQ8 tail block tag promoted");
  }
  CHECK_TRUE(tags[7 * kHotCap + 0] != 1u, "HQ8 non-tail block0 not tagged");
  std::vector<uint16_t> out_hot(static_cast<size_t>(nrows) * kLatent);
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos_d, out_d, nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out_hot.data(), out_d, out_hot.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(out_hot.data(), ref_deq.data(), out_hot.size() * 2) == 0,
             "HQ8 allow_hot gather = dequant(quant) reference bitwise");
  // Corrupt host pages of hot blocks 1..4: hot serves its deterministic dequant copy.
  for (int r = kBlock; r < nrows; ++r) {
    std::memset(t.host_codes(7, r / kBlock, r % kBlock), 0x7e, kLatent);
    *t.host_scale_word(7, r / kBlock, r % kBlock) = 0x7c007c00u;
  }
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos_d, out_d, nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint16_t> out(static_cast<size_t>(nrows) * kLatent);
  CHECK_CUDA(cudaMemcpy(out.data(), out_d, out.size() * 2, cudaMemcpyDeviceToHost));
  for (int r = kBlock; r < nrows; ++r)
    CHECK_TRUE(std::memcmp(&out[static_cast<size_t>(r) * kLatent],
                           &ref_deq[static_cast<size_t>(r) * kLatent], kRowBytes) == 0,
               "HQ8 hot-hit ignores corrupted host and returns dequantized value");
  // Restore authoritative host and L3-like clear_hot: host-only gather bitwise == hot gather.
  for (int r = 0; r < nrows; ++r) {
    const int vb = r / kBlock, off = r % kBlock;
    // Host pages are pinned UVA-mapped: restore authoritative bytes directly.
    std::memcpy(t.host_codes(7, vb, off),
                &ref_codes[static_cast<size_t>(r) * kLatent], kLatent);
    const uint32_t sw = static_cast<uint32_t>(ref_sc[r]) |
                        (static_cast<uint32_t>(ref_sk[r]) << 16);
    std::memcpy(t.host_scale_word(7, vb, off), &sw, 4);
  }
  CHECK_OK(onecat_hy41_host_kv_clear_hot(&t.desc, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, pos_d, out_d, nrows, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint16_t> out_host(static_cast<size_t>(nrows) * kLatent);
  CHECK_CUDA(cudaMemcpy(out_host.data(), out_d, out_host.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(out_host.data(), out_hot.data(), out_host.size() * 2) == 0,
             "HQ8 L3-like cold/hot-restart gather bitwise identical");
  CHECK_TRUE(std::memcmp(out_host.data(), ref_deq.data(), out_host.size() * 2) == 0,
             "HQ8 host-only gather = dequant reference bitwise");

  // allow_hot=0 overwrite block1 rows0..7: tag cleared, host dequant new source.
  {
    std::vector<uint16_t> s2(8 * kLatent);
    for (int r = 0; r < 8; ++r)
      for (int i = 0; i < kLatent; ++i)
        s2[r * kLatent + i] = test_half_bits(9000u + static_cast<uint32_t>(r), i);
    std::vector<uint8_t> c2(8 * kLatent);
    std::vector<uint16_t> d2(8 * kLatent);
    uint16_t sc2[8], sk2[8];
    for (int r = 0; r < 8; ++r)
      hq8_ref_encode_row(&s2[r * kLatent], &c2[r * kLatent], sc2[r], sk2[r], &d2[r * kLatent]);
    uint16_t* s2_d = nullptr;
    int32_t* sl2_d = nullptr;
    CHECK_CUDA(cudaMalloc(&s2_d, s2.size() * 2));
    CHECK_CUDA(cudaMalloc(&sl2_d, 8 * 4));
    CHECK_CUDA(cudaMemcpy(s2_d, s2.data(), s2.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int32_t> sl2(8);
    for (int r = 0; r < 8; ++r) sl2[r] = kBlock + r;
    CHECK_CUDA(cudaMemcpy(sl2_d, sl2.data(), 8 * 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 7, s2_d, sl2_d, 8, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t* p2d = nullptr;
    CHECK_CUDA(cudaMalloc(&p2d, 8 * 4));
    CHECK_CUDA(cudaMemcpy(p2d, sl2.data(), 8 * 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 7, bt_d, p2d, out_d, 8, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> o2(8 * kLatent);
    CHECK_CUDA(cudaMemcpy(o2.data(), out_d, o2.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(o2.data(), d2.data(), o2.size() * 2) == 0,
               "HQ8 allow_hot=0 overwrite host dequant");
    cudaFree(s2_d);
    cudaFree(sl2_d);
    cudaFree(p2d);
  }
  // Single-token allow_hot=1: hot dequant, corrupt host ignored, allow_hot=0 resets.
  {
    const int slot = 2 * kBlock + 0;
    std::vector<uint16_t> s1(kLatent), s1d(kLatent);
    uint8_t c1[576];
    uint16_t sc1 = 0, sk1 = 0;
    for (int i = 0; i < kLatent; ++i) s1[i] = test_half_bits(12000u, i);
    hq8_ref_encode_row(s1.data(), c1, sc1, sk1, s1d.data());
    uint16_t* s1_d = nullptr;
    int32_t* sl1_d = nullptr;
    CHECK_CUDA(cudaMalloc(&s1_d, kRowBytes));
    CHECK_CUDA(cudaMalloc(&sl1_d, 4));
    CHECK_CUDA(cudaMemcpy(s1_d, s1.data(), kRowBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sl1_d, &slot, 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 8, s1_d, sl1_d, 1, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t* pos3_d = nullptr;
    int32_t pos3 = slot;
    CHECK_CUDA(cudaMalloc(&pos3_d, 4));
    CHECK_CUDA(cudaMemcpy(pos3_d, &pos3, 4, cudaMemcpyHostToDevice));
    std::vector<uint16_t> got(kLatent);
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 8, bt_d, pos3_d, out_d, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got.data(), s1d.data(), kRowBytes) == 0,
               "HQ8 single-token hot dequant");
    std::memset(t.host_codes(8, 2, 0), 0x33, kLatent);
    *t.host_scale_word(8, 2, 0) = 0x7c007c00u;
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 8, bt_d, pos3_d, out_d, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got.data(), s1d.data(), kRowBytes) == 0,
               "HQ8 single-token hot ignores corrupted host");
    std::vector<uint16_t> s2(kLatent), s2d(kLatent);
    uint8_t c2b[576];
    uint16_t sc2 = 0, sk2 = 0;
    for (int i = 0; i < kLatent; ++i) s2[i] = test_half_bits(13000u, i);
    hq8_ref_encode_row(s2.data(), c2b, sc2, sk2, s2d.data());
    CHECK_CUDA(cudaMemcpy(s1_d, s2.data(), kRowBytes, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, 8, s1_d, sl1_d, 1, 0, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, 8, bt_d, pos3_d, out_d, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got.data(), out_d, kRowBytes, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got.data(), s2d.data(), kRowBytes) == 0,
               "HQ8 allow_hot=0 single-token dequant");
    cudaFree(s1_d);
    cudaFree(sl1_d);
    cudaFree(pos3_d);
  }
  // Hot-slot collision: blocks0 and4 share slot0; both tail; both expose dequant.
  {
    const int lc = 9, n2 = 32;
    std::vector<uint16_t> s2(static_cast<size_t>(n2) * kLatent);
    std::vector<uint16_t> d2(static_cast<size_t>(n2) * kLatent);
    for (int r = 0; r < n2; ++r)
      for (int i = 0; i < kLatent; ++i)
        s2[static_cast<size_t>(r) * kLatent + i] = test_half_bits(15000u + static_cast<uint32_t>(r), i);
    std::vector<uint8_t> ctmp(kLatent);
    for (int r = 0; r < n2; ++r) {
      uint16_t sc = 0, sk = 0;
      hq8_ref_encode_row(&s2[static_cast<size_t>(r) * kLatent], ctmp.data(), sc, sk,
                         &d2[static_cast<size_t>(r) * kLatent]);
    }
    std::vector<int32_t> sl(n2);
    for (int r = 0; r < n2; ++r) sl[r] = (r < kBlock) ? r : (4 * kBlock + (r - kBlock));
    uint16_t* s2_d = nullptr;
    int32_t* sl_d = nullptr;
    CHECK_CUDA(cudaMalloc(&s2_d, s2.size() * 2));
    CHECK_CUDA(cudaMalloc(&sl_d, n2 * 4));
    CHECK_CUDA(cudaMemcpy(s2_d, s2.data(), s2.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sl_d, sl.data(), n2 * 4, cudaMemcpyHostToDevice));
    CHECK_OK(onecat_hy41_host_kv_scatter(&t.desc, lc, s2_d, sl_d, n2, 1, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(tags.data(), t.tags, tags.size() * 8, cudaMemcpyDeviceToHost));
    const int owner = static_cast<int>(tags[lc * kHotCap + 0]) - 1;
    CHECK_TRUE(owner == 0 || owner == 4, "HQ8 collision tag owner is block0 or block4");
    CHECK_OK(onecat_hy41_host_kv_gather_sparse(&t.desc, lc, bt_d, sl_d, out_d, n2, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> o2(static_cast<size_t>(n2) * kLatent);
    CHECK_CUDA(cudaMemcpy(o2.data(), out_d, o2.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(o2.data(), d2.data(), o2.size() * 2) == 0,
               "HQ8 collision winner/loser both dequantized bitwise");
    cudaFree(s2_d);
    cudaFree(sl_d);
  }
  cudaFree(src_d);
  cudaFree(slots_d);
  cudaFree(bt_d);
  cudaFree(pos_d);
  cudaFree(out_d);
  t.release();
  std::printf("[PASS] HQ8 scatter/gather/hot-tail/collision OK\n");
  return true;
}

bool test_hq8_fast_page_export_import() {
  Hq8Tier t;
  if (!t.alloc()) return false;
  const int block_id = 1;
  const size_t blk_halfs = static_cast<size_t>(kBlock) * kLatent;
  std::vector<uint16_t> src(static_cast<size_t>(kLayers) * blk_halfs);
  std::vector<uint8_t> exp_codes(static_cast<size_t>(kLayers) * kBlock * kLatent);
  std::vector<uint16_t> exp_deq(static_cast<size_t>(kLayers) * blk_halfs);
  std::vector<uint16_t> exp_sc(kLayers * kBlock), exp_sk(kLayers * kBlock);
  for (int li = 0; li < kLayers; ++li) {
    for (int off = 0; off < kBlock; ++off) {
      const size_t base = (static_cast<size_t>(li) * kBlock + off) * kLatent;
      if (off < 8) {
        hq8_make_special_row(off, &src[base]);
      } else {
        const float rowscale = std::ldexp(1.0f, (off % 7) - 3);  // 2^-3..2^3
        for (int i = 0; i < kLatent; ++i)
          src[base + i] =
              hq8_bounded_half(rowscale, static_cast<uint32_t>(li * 1000 + off), i);
      }
      hq8_ref_encode_row(&src[base],
                         &exp_codes[base],
                         exp_sc[li * kBlock + off], exp_sk[li * kBlock + off],
                         &exp_deq[base]);
    }
    CHECK_CUDA(cudaMemcpy(t.hot_row(li, block_id, 0),
                          &src[static_cast<size_t>(li) * blk_halfs],
                          blk_halfs * 2, cudaMemcpyHostToDevice));
  }
  void* page = nullptr;
  void* page2 = nullptr;
  CHECK_CUDA(cudaHostAlloc(&page, kHq8PageBytes,
                           cudaHostAllocMapped | cudaHostAllocPortable));
  CHECK_CUDA(cudaHostAlloc(&page2, kHq8PageBytes,
                           cudaHostAllocMapped | cudaHostAllocPortable));
  std::memset(page, 0xAA, kHq8PageBytes);
  std::memset(page2, 0x55, kHq8PageBytes);
  CHECK_OK(onecat_hy41_kv_export_hot_to_hq8_page(&t.desc, block_id, page, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  const uint8_t* pg = static_cast<const uint8_t*>(page);
  size_t bad = 0;
  for (int li = 0; li < kLayers; ++li) {
    const uint8_t* lpg = pg + static_cast<size_t>(li) * kHq8BlockBytes;
    for (int off = 0; off < kBlock; ++off) {
      const size_t base = (static_cast<size_t>(li) * kBlock + off) * kLatent;
      for (int i = 0; i < kLatent; ++i)
        if (lpg[off * kLatent + i] != exp_codes[base + i]) ++bad;
      const uint8_t* sp = lpg + kBlock * kLatent + off * 4;
      uint32_t sw = 0;
      std::memcpy(&sw, sp, 4);
      if (static_cast<uint16_t>(sw & 0xffffu) != exp_sc[li * kBlock + off] ||
          static_cast<uint16_t>(sw >> 16) != exp_sk[li * kBlock + off])
        ++bad;
    }
  }
  CHECK_TRUE(bad == 0, "HQ8 page export layout/bytes match reference [layer][codes][scales]");
  for (int li = 0; li < kLayers; ++li)
    CHECK_CUDA(cudaMemset(t.hot_row(li, block_id, 0), 0, blk_halfs * 2));
  CHECK_OK(onecat_hy41_kv_import_hq8_page_to_hot(&t.desc, block_id, page, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  for (int li = 0; li < kLayers; ++li) {
    std::vector<uint16_t> got(blk_halfs);
    CHECK_CUDA(cudaMemcpy(got.data(), t.hot_row(li, block_id, 0), blk_halfs * 2,
                          cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(got.data(), &exp_deq[static_cast<size_t>(li) * blk_halfs],
                           blk_halfs * 2) == 0,
               "HQ8 page import dequantizes to reference FP16");
  }
  CHECK_OK(onecat_hy41_kv_export_hot_to_hq8_page(&t.desc, block_id, page2, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_TRUE(std::memcmp(page, page2, kHq8PageBytes) == 0,
             "HQ8 export/import/export idempotent page bytes");
  // Upper bound block_id (hot_capacity dummy slot) and validation errors.
  CHECK_OK(onecat_hy41_kv_export_hot_to_hq8_page(&t.desc, kHotCap, page2, nullptr));
  CHECK_OK(onecat_hy41_kv_import_hq8_page_to_hot(&t.desc, kHotCap, page2, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_hq8_page(&t.desc, kHotCap + 1, page2, nullptr) != ONECAT_OK,
             "HQ8 export rejects out-of-range block_id");
  CHECK_TRUE(onecat_hy41_kv_import_hq8_page_to_hot(&t.desc, kHotCap + 1, page2, nullptr) != ONECAT_OK,
             "HQ8 import rejects out-of-range block_id");
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_hq8_page(&t.desc, block_id, nullptr, nullptr) != ONECAT_OK,
             "HQ8 export rejects null page");
  OnecatHy41HostKvDesc bad_hq8 = t.desc;
  bad_hq8.kv_hq8 = 0;
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_hq8_page(&bad_hq8, block_id, page2, nullptr) != ONECAT_OK,
             "HQ8 export rejects kv_hq8=0 desc");
  bad_hq8 = t.desc;
  bad_hq8.kv_fp8 = 1;
  bad_hq8.kv_hq8 = 1;
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_hq8_page(&bad_hq8, block_id, page2, nullptr) != ONECAT_OK,
             "HQ8 export rejects both codecs set");
  CHECK_TRUE(onecat_hy41_host_kv_gather(&bad_hq8, 0, nullptr, nullptr, 1, 0, nullptr) != ONECAT_OK,
             "HQ8 ops reject both codecs set");
  // FP8 export path still rejects HQ8 desc (codec separation).
  CHECK_TRUE(onecat_hy41_kv_export_hot_to_fp8_page(&t.desc, block_id, page2, nullptr) != ONECAT_OK,
             "FP8 export rejects kv_hq8 desc");
  cudaFreeHost(page);
  cudaFreeHost(page2);
  t.release();
  std::printf("[PASS] HQ8 fast-path page export/import roundtrip OK (page=%zu B)\n",
              kHq8PageBytes);
  return true;
}

bool test_hq8_all() {
  bool ok = true;
  ok = test_hq8_reference_and_seed() && ok;
  ok = test_hq8_scatter_gather_and_hot_tail() && ok;
  ok = test_hq8_fast_page_export_import() && ok;
  return ok;
}

}  // namespace

int main() {
  Tier t;
  bool ok = t.alloc();
  if (ok) ok = test_seed_and_identity_gather(t);
  if (ok) ok = test_overflow_scatter_hot_and_invalidation(t);
  if (ok) ok = test_multi_token_hot_tail(t);
  t.release();
  if (ok) ok = test_fp8_all();
  if (ok) ok = test_hq8_all();
  if (!ok) {
    std::fprintf(stderr, "[FAIL] test_hy41_host_kv\n");
    return 1;
  }
  std::printf("[PASS] test_hy41_host_kv: seed/scatter/gather/sparse/hot-invalidate + FP8 + HQ8 OK\n");
  return 0;
}
