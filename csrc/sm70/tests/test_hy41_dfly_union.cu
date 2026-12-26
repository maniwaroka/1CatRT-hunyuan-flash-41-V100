// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — DFly target-verify union-index CTest:
//   - `onecat_hy41_dfly_union_indices` merges T<=8 sorted sparse selection
//     lists into a deterministic sorted unique union and produces per-entry
//     row_idx[T, sel_stride] for compact mask_mode=2 attention.
//   - exhaustive CPU-reference checks: realistic overlapping verify rows
//     (T=8, stride=2048, u_cap=16384), empty rows, mixed padding/negative/
//     duplicate entries, count > stride clamping, worst-case all-unique
//     (16384 union), T=1, T=0 and argument validation.
//   - decode-shaped latency microbench (overlapping + worst-case).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 / CUDA.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

struct SessGuard {
  OnecatSession s = nullptr;
  ~SessGuard() {
    if (s != nullptr) {
      onecat_session_sync(s);
      onecat_session_destroy(s);
    }
  }
};

struct Buf {
  OnecatSession sess;
  void* p = nullptr;
  Buf(OnecatSession s, size_t bytes) : sess(s) {
    if (bytes == 0) bytes = 4;
    if (onecat_vram_alloc(sess, bytes, &p) != ONECAT_OK) p = nullptr;
  }
  ~Buf() {
    if (p) onecat_vram_free(sess, p);
  }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
};

template <typename T>
bool upload(const Buf& b, const std::vector<T>& v, OnecatStream st) {
  return v.empty() || onecat_memcpy_h2d_async(b.p, v.data(), v.size() * sizeof(T), st) ==
                          ONECAT_OK;
}
template <typename T>
bool download(const Buf& b, std::vector<T>& v, size_t count, OnecatStream st) {
  v.resize(count);
  if (count == 0) return true;
  if (onecat_memcpy_d2h_async(v.data(), b.p, count * sizeof(T), st) != ONECAT_OK)
    return false;
  return onecat_stream_sync(st) == ONECAT_OK;
}

struct UnionCase {
  const char* tag;
  int32_t T, stride, u_cap;
  std::vector<int32_t> sel_idx;    // T * stride
  std::vector<int32_t> sel_count;  // T
};

struct UnionRef {
  std::vector<int32_t> union_pos;
  std::vector<int32_t> row_idx;
  int32_t count = 0;
};

UnionRef cpu_union(const UnionCase& c) {
  UnionRef r;
  std::vector<int32_t> all;
  for (int32_t row = 0; row < c.T; ++row) {
    int32_t cnt = std::min(c.sel_count[row], c.stride);
    if (cnt < 0) cnt = 0;
    for (int32_t j = 0; j < cnt; ++j) {
      const int32_t p = c.sel_idx[static_cast<size_t>(row) * c.stride + j];
      if (p >= 0) all.push_back(p);
    }
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  r.union_pos = all;
  r.count = static_cast<int32_t>(all.size());
  r.row_idx.assign(static_cast<size_t>(c.T) * c.stride, -1);
  for (int32_t row = 0; row < c.T; ++row) {
    int32_t cnt = std::min(c.sel_count[row], c.stride);
    if (cnt < 0) cnt = 0;
    for (int32_t j = 0; j < cnt; ++j) {
      const int32_t p = c.sel_idx[static_cast<size_t>(row) * c.stride + j];
      if (p < 0) continue;
      const auto it = std::lower_bound(all.begin(), all.end(), p);
      if (it == all.end() || *it != p) {
        std::fprintf(stderr, "[BUG] cpu_union missing %d\n", p);
        std::exit(2);
      }
      r.row_idx[static_cast<size_t>(row) * c.stride + j] =
          static_cast<int32_t>(it - all.begin());
    }
  }
  return r;
}

bool run_case(OnecatSession sess, OnecatStream st, const UnionCase& c,
              bool quiet = false) {
  const UnionRef ref = cpu_union(c);
  const size_t n_sel = static_cast<size_t>(c.T) * c.stride;
  Buf dsel(sess, std::max<size_t>(1, n_sel) * 4);
  Buf dcnt(sess, std::max<size_t>(1, c.T) * 4);
  Buf dunion(sess, std::max<size_t>(1, c.u_cap) * 4);
  Buf drow(sess, std::max<size_t>(1, n_sel) * 4);
  Buf dcount(sess, 4);
  if (!dsel.p || !dcnt.p || !dunion.p || !drow.p || !dcount.p) {
    std::fprintf(stderr, "[FAIL] %s alloc\n", c.tag);
    ++g_failures;
    return false;
  }
  if (!upload(dsel, c.sel_idx, st) || !upload(dcnt, c.sel_count, st)) {
    std::fprintf(stderr, "[FAIL] %s upload\n", c.tag);
    ++g_failures;
    return false;
  }
  OnecatHy41DflyUnionDesc d{};
  d.sel_idx = static_cast<const int32_t*>(dsel.p);
  d.sel_count = static_cast<const int32_t*>(dcnt.p);
  d.union_pos = static_cast<int32_t*>(dunion.p);
  d.row_idx = static_cast<int32_t*>(drow.p);
  d.union_count = static_cast<int32_t*>(dcount.p);
  d.num_tokens = c.T;
  d.sel_stride = c.stride;
  d.u_cap = c.u_cap;
  const OnecatStatus sst = onecat_hy41_dfly_union_indices(&d, st);
  if (sst != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] %s status=%d (%s)\n", c.tag, (int)sst,
                 onecat_last_error());
    ++g_failures;
    return false;
  }
  std::vector<int32_t> got_union, got_row, got_cnt;
  if (!download(dunion, got_union, static_cast<size_t>(std::max(1, ref.count)), st) ||
      !download(drow, got_row, n_sel, st) ||
      !download(dcount, got_cnt, 1, st)) {
    std::fprintf(stderr, "[FAIL] %s download\n", c.tag);
    ++g_failures;
    return false;
  }
  bool ok = true;
  if (got_cnt[0] != ref.count) {
    std::fprintf(stderr, "[FAIL] %s union_count got=%d ref=%d\n", c.tag,
                 got_cnt[0], ref.count);
    ok = false;
  }
  for (int32_t i = 0; i < ref.count && i < got_union.size(); ++i) {
    if (got_union[i] != ref.union_pos[i]) {
      std::fprintf(stderr, "[FAIL] %s union_pos[%d] got=%d ref=%d\n", c.tag, i,
                   got_union[i], ref.union_pos[i]);
      ok = false;
      break;
    }
  }
  for (size_t i = 0; i < n_sel; ++i) {
    if (got_row[i] != ref.row_idx[i]) {
      std::fprintf(stderr,
                   "[FAIL] %s row_idx[%zu] (r=%zu,j=%zu) got=%d ref=%d\n",
                   c.tag, i, i / c.stride, i % c.stride, got_row[i],
                   ref.row_idx[i]);
      ok = false;
      break;
    }
  }
  // Semantic cross-check: row_idx must invert to union_pos.
  for (int32_t row = 0; row < c.T && ok; ++row) {
    int32_t cnt = std::min(c.sel_count[row], c.stride);
    if (cnt < 0) cnt = 0;
    for (int32_t j = 0; j < cnt; ++j) {
      const size_t idx = static_cast<size_t>(row) * c.stride + j;
      const int32_t p = c.sel_idx[idx];
      if (p < 0) {
        if (got_row[idx] != -1) {
          std::fprintf(stderr, "[FAIL] %s negative entry mapped\n", c.tag);
          ok = false;
          break;
        }
      } else {
        const int32_t u = got_row[idx];
        if (u < 0 || u >= ref.count || got_union[u] != p) {
          std::fprintf(stderr, "[FAIL] %s row_idx inverse failed\n", c.tag);
          ok = false;
          break;
        }
      }
    }
  }
  if (!quiet) {
    std::printf("[%s] %-22s T=%d stride=%d u_cap=%d union=%d max_abs=0\n",
                ok ? "PASS" : "FAIL", c.tag, c.T, c.stride, c.u_cap, ref.count);
  }
  if (!ok) ++g_failures;
  return ok;
}

std::vector<int32_t> sorted_row(std::vector<int32_t> v, int32_t stride) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  if (static_cast<int32_t>(v.size()) > stride) v.resize(stride);
  v.resize(stride, -1);
  return v;
}

UnionCase make_realistic(int32_t T, int32_t stride) {
  // Realistic verify selection: each row picks 500 pools from a shared pool
  // of 600 + 11 row-specific pools (511 pools * 4 tokens = 2044) + own tail
  // (4 tokens), overlapping heavily across rows but distinct enough to test
  // union/dedup/mapping; union ~2.1-2.6k.
  UnionCase c{};
  c.tag = "realistic-overlap";
  c.T = T;
  c.stride = stride;
  c.u_cap = static_cast<int32_t>(T * stride);
  c.sel_idx.assign(static_cast<size_t>(T) * stride, -1);
  c.sel_count.assign(T, 0);
  std::mt19937 rng(20261226);
  for (int32_t r = 0; r < T; ++r) {
    std::vector<int32_t> pools;
    std::vector<int32_t> common(600);
    for (int i = 0; i < 600; ++i) common[i] = i;
    std::shuffle(common.begin(), common.end(), rng);
    for (int i = 0; i < 500; ++i) pools.push_back(common[i]);
    for (int i = 0; i < 11; ++i) pools.push_back(600 + r * 16 + i);
    std::sort(pools.begin(), pools.end());
    std::vector<int32_t> row;
    for (int32_t p : pools)
      for (int t = 0; t < 4; ++t) row.push_back(p * 4 + t);
    // Own tail group tokens overlap neighbor rows (verify tokens).
    for (int t = 0; t < 4; ++t) row.push_back(12000 + r * 2 + t);
    row = sorted_row(std::move(row), stride);
    c.sel_count[r] = static_cast<int32_t>(
        std::min<int32_t>(stride, 511 * 4 + 4));
    std::copy(row.begin(), row.end(),
              c.sel_idx.begin() + static_cast<size_t>(r) * stride);
  }
  return c;
}

bool run_perf(OnecatSession sess, OnecatStream st) {
  const int32_t T = 8, stride = 2048, u_cap = 16384;
  auto bench = [&](const UnionCase& c, const char* tag, int iters) {
    const size_t n_sel = static_cast<size_t>(T) * stride;
    Buf dsel(sess, n_sel * 4), dcnt(sess, T * 4), dunion(sess, u_cap * 4),
        drow(sess, n_sel * 4), dcount(sess, 4);
    if (!upload(dsel, c.sel_idx, st) || !upload(dcnt, c.sel_count, st)) {
      std::fprintf(stderr, "[FAIL] perf upload %s\n", tag);
      ++g_failures;
      return;
    }
    OnecatHy41DflyUnionDesc d{};
    d.sel_idx = static_cast<const int32_t*>(dsel.p);
    d.sel_count = static_cast<const int32_t*>(dcnt.p);
    d.union_pos = static_cast<int32_t*>(dunion.p);
    d.row_idx = static_cast<int32_t*>(drow.p);
    d.union_count = static_cast<int32_t*>(dcount.p);
    d.num_tokens = T;
    d.sel_stride = stride;
    d.u_cap = u_cap;
    for (int w = 0; w < 10; ++w)
      if (onecat_hy41_dfly_union_indices(&d, st) != ONECAT_OK) {
        ++g_failures;
        return;
      }
    onecat_stream_sync(st);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
      if (onecat_hy41_dfly_union_indices(&d, st) != ONECAT_OK) {
        ++g_failures;
        return;
      }
    onecat_stream_sync(st);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::vector<int32_t> cnt;
    download(dcount, cnt, 1, st);
    std::printf("[PERF] dfly union %-18s T=8 stride=2048 union=%d: %.4f ms/call\n",
                tag, cnt.empty() ? -1 : cnt[0], ms);
  };
  const UnionCase realistic = make_realistic(T, stride);
  bench(realistic, "realistic-overlap", 100);
  UnionCase worst{};
  worst.tag = "all-unique";
  worst.T = T;
  worst.stride = stride;
  worst.u_cap = u_cap;
  worst.sel_idx.assign(static_cast<size_t>(T) * stride, -1);
  worst.sel_count.assign(T, stride);
  for (int32_t r = 0; r < T; ++r)
    for (int32_t j = 0; j < stride; ++j)
      worst.sel_idx[static_cast<size_t>(r) * stride + j] = r * stride + j;
  bench(worst, "all-unique-16k", 100);
  return true;
}

}  // namespace

int main() {
  SessGuard guard;
  if (onecat_session_create(0, &guard.s) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatSession sess = guard.s;
  OnecatStream st = onecat_session_compute_stream(sess);
  bool ok = true;

  // 1. Realistic overlapping verify rows (T=8, stride=2048, u_cap=16384).
  {
    const UnionCase c = make_realistic(8, 2048);
    ok = run_case(sess, st, c) && ok;
  }
  // 2. Empty rows.
  {
    UnionCase c{};
    c.tag = "all-empty";
    c.T = 8;
    c.stride = 2048;
    c.u_cap = 16384;
    c.sel_idx.assign(static_cast<size_t>(c.T) * c.stride, -1);
    c.sel_count.assign(c.T, 0);
    ok = run_case(sess, st, c) && ok;
  }
  // 3. Mixed negative/duplicate entries, zero-count row, shared values.
  {
    UnionCase c{};
    c.tag = "mixed-pad-dups";
    c.T = 3;
    c.stride = 64;
    c.u_cap = 192;
    c.sel_idx.assign(static_cast<size_t>(c.T) * c.stride, -1);
    c.sel_count = {0, 5, 3};
    const int32_t r1[5] = {1, -5, 4, 4, 9};
    std::copy(r1, r1 + 5, c.sel_idx.begin() + 1 * c.stride);
    const int32_t r2[3] = {0, 4, 7};
    std::copy(r2, r2 + 3, c.sel_idx.begin() + 2 * c.stride);
    ok = run_case(sess, st, c) && ok;
  }
  // 4. Worst case all unique: union == T*stride == 16384.
  {
    UnionCase c{};
    c.tag = "all-unique-16k";
    c.T = 8;
    c.stride = 2048;
    c.u_cap = 16384;
    c.sel_idx.assign(static_cast<size_t>(c.T) * c.stride, -1);
    c.sel_count.assign(c.T, c.stride);
    for (int32_t r = 0; r < c.T; ++r)
      for (int32_t j = 0; j < c.stride; ++j)
        c.sel_idx[static_cast<size_t>(r) * c.stride + j] = r * c.stride + j;
    ok = run_case(sess, st, c) && ok;
  }
  // 5. T=1 identity union.
  {
    UnionCase c{};
    c.tag = "t1-identity";
    c.T = 1;
    c.stride = 2048;
    c.u_cap = 2048;
    c.sel_idx.assign(2048, -1);
    c.sel_count = {2048};
    for (int32_t j = 0; j < 2048; ++j) c.sel_idx[j] = j * 7 + 3;
    ok = run_case(sess, st, c) && ok;
  }
  // 6. count > stride clamps to stride; padding stays -1.
  {
    UnionCase c{};
    c.tag = "count-clamp";
    c.T = 2;
    c.stride = 32;
    c.u_cap = 64;
    c.sel_idx.assign(static_cast<size_t>(c.T) * c.stride, -1);
    c.sel_count = {100, 4};
    for (int32_t j = 0; j < c.stride; ++j) {
      c.sel_idx[j] = j * 2;
      c.sel_idx[c.stride + j] = (j < 4) ? (j * 3 + 1) : -1;
    }
    ok = run_case(sess, st, c) && ok;
  }
  // 6b. Wide position range (> bitset cap) exercises the sort fallback.
  {
    UnionCase c{};
    c.tag = "wide-range-fallback";
    c.T = 4;
    c.stride = 128;
    c.u_cap = 512;
    c.sel_idx.assign(static_cast<size_t>(c.T) * c.stride, -1);
    c.sel_count.assign(c.T, 0);
    for (int32_t r = 0; r < c.T; ++r) {
      std::vector<int32_t> vals;
      for (int32_t j = 0; j < 100; ++j)
        vals.push_back(100000000 + r * 1000000 + ((j * 37) % 200) * 5000);
      vals = sorted_row(std::move(vals), c.stride);
      c.sel_count[r] = 100;
      std::copy(vals.begin(), vals.end(),
                c.sel_idx.begin() + static_cast<size_t>(r) * c.stride);
    }
    ok = run_case(sess, st, c) && ok;
  }
  // 7. T=0: union_count = 0.
  {
    UnionCase c{};
    c.tag = "t0-empty";
    c.T = 0;
    c.stride = 2048;
    c.u_cap = 16384;
    c.sel_idx.assign(1, -1);
    c.sel_count.assign(1, 0);
    ok = run_case(sess, st, c) && ok;
  }
  // 8. Validation errors.
  {
    OnecatHy41DflyUnionDesc d{};
    Buf bsel(sess, 64), bcnt(sess, 64), bunion(sess, 256), brow(sess, 256),
        bcount(sess, 4);
    d.sel_idx = static_cast<const int32_t*>(bsel.p);
    d.sel_count = static_cast<const int32_t*>(bcnt.p);
    d.union_pos = static_cast<int32_t*>(bunion.p);
    d.row_idx = static_cast<int32_t*>(brow.p);
    d.union_count = static_cast<int32_t*>(bcount.p);
    d.num_tokens = 8;
    d.sel_stride = 2048;
    d.u_cap = 16384;
    const bool ok_null = onecat_hy41_dfly_union_indices(nullptr, st) != ONECAT_OK;
    d.num_tokens = 9;
    const bool ok_t = onecat_hy41_dfly_union_indices(&d, st) == ONECAT_ERR_INVALID_ARG;
    d.num_tokens = 8;
    d.u_cap = 16383;
    const bool ok_cap = onecat_hy41_dfly_union_indices(&d, st) == ONECAT_ERR_INVALID_ARG;
    d.u_cap = 16384;
    d.sel_stride = 0;
    const bool ok_stride =
        onecat_hy41_dfly_union_indices(&d, st) == ONECAT_ERR_INVALID_ARG;
    d.sel_stride = 2048;
    d.union_pos = nullptr;
    const bool ok_ptr =
        onecat_hy41_dfly_union_indices(&d, st) == ONECAT_ERR_INVALID_ARG;
    const bool vok = ok_null && ok_t && ok_cap && ok_stride && ok_ptr;
    std::printf("[%s] %-22s (null/num_tokens/u_cap/stride/ptr)\n",
                vok ? "PASS" : "FAIL", "validation-errors");
    if (!vok) ++g_failures;
    ok = vok && ok;
  }

  if (ok) {
    if (!run_perf(sess, st)) ok = false;
  }
  std::printf("test_hy41_dfly_union: %s (%d failures)\n",
              ok ? "PASS" : "FAIL", g_failures);
  return ok ? 0 : 1;
}
