// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Standalone SM70 CTest for M1.5 IndexPool kernels:
//   - onecat_hy41_indexer_pool_fp16 (G>=4, non-zero pool start) vs CPU FP32 ref
//   - onecat_hy41_indexer_score_accum_fp32 (16 heads, init + accumulate)
//   - onecat_hy41_indexer_select_fp16 (T=2049/4096/8192-equivalent positions,
//     top-511 set, sorted ascending, own tail, deterministic ties, -1 padding)
//   - onecat_hy41_kv_gather_sparse_fp16 (paged 576-F16 rows, invalid slots)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 / CUDA.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__, \
                   __LINE__, (msg), onecat_last_error());                    \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d (last_error='%s')\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),           \
                   onecat_last_error());                                       \
      ++g_failures;                                                            \
      return false;                                                            \
    }                                                                          \
  } while (0)

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct Buf {
  OnecatSession sess;
  void* p = nullptr;
  Buf(OnecatSession s, size_t bytes) : sess(s) {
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
  if (v.empty()) return true;
  return onecat_memcpy_h2d_async(b.p, v.data(), v.size() * sizeof(T), st) ==
         ONECAT_OK;
}
template <typename T>
bool download(const Buf& b, std::vector<T>& v, size_t count, OnecatStream st) {
  v.resize(count);
  if (count == 0) return true;
  if (onecat_memcpy_d2h_async(v.data(), b.p, count * sizeof(T), st) !=
      ONECAT_OK)
    return false;
  return onecat_stream_sync(st) == ONECAT_OK;
}

std::mt19937 g_rng(2026);
float randf(float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}
bool near(float a, float b, float atol, float rtol) {
  return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

// ============================================================================
// 1. Pool kernel vs CPU reference
// ============================================================================
bool test_pool(const Ctx& ctx) {
  constexpr int DIM = 128, KP = 4, G = 5, START = 3, MAXPOS = 64;
  constexpr float EPS = 1e-5f;
  const double theta = 1e7;
  const int rows = KP * G;
  std::vector<half> ik(rows * DIM);
  for (auto& v : ik) v = __float2half_rn(randf(-1.0f, 1.0f));
  std::vector<float> wv(DIM * DIM), wg(DIM * DIM), ape(KP * DIM),
      kn(DIM), cs(MAXPOS * 64);
  for (auto& v : wv) v = randf(-0.15f, 0.15f);
  for (auto& v : wg) v = randf(-0.15f, 0.15f);
  for (auto& v : ape) v = randf(-0.3f, 0.3f);
  for (auto& v : kn) v = randf(0.5f, 1.5f);
  for (int p = 0; p < MAXPOS; ++p) {
    for (int i = 0; i < 32; ++i) {
      const double freq = std::pow(theta, -2.0 * i / 64.0);
      const double ang = static_cast<double>(p) * freq;
      cs[p * 64 + i] = static_cast<float>(std::cos(ang));
      cs[p * 64 + 32 + i] = static_cast<float>(std::sin(ang));
    }
  }
  Buf d_ik(ctx.sess, ik.size() * 2), d_wv(ctx.sess, wv.size() * 4),
      d_wg(ctx.sess, wg.size() * 4), d_ape(ctx.sess, ape.size() * 4),
      d_kn(ctx.sess, kn.size() * 4), d_cs(ctx.sess, cs.size() * 4),
      d_out(ctx.sess, G * DIM * 2);
  CHECK_TRUE(d_ik.p && d_wv.p && d_wg.p && d_ape.p && d_kn.p && d_cs.p &&
                 d_out.p,
             "pool alloc");
  CHECK_TRUE(upload(d_ik, ik, ctx.stream) && upload(d_wv, wv, ctx.stream) &&
                 upload(d_wg, wg, ctx.stream) &&
                 upload(d_ape, ape, ctx.stream) &&
                 upload(d_kn, kn, ctx.stream) &&
                 upload(d_cs, cs, ctx.stream),
             "pool upload");
  OnecatHy41IndexerPoolDesc d{};
  d.ik = d_ik.p;
  d.w_value = static_cast<const float*>(d_wv.p);
  d.w_gate = static_cast<const float*>(d_wg.p);
  d.intra_group_ape = static_cast<const float*>(d_ape.p);
  d.key_norm = static_cast<const float*>(d_kn.p);
  d.cos_sin_cache = static_cast<const float*>(d_cs.p);
  d.pooled = d_out.p;
  d.num_groups = G;
  d.pool_start_index = START;
  d.max_position = MAXPOS;
  d.eps = EPS;
  CHECK_OK(onecat_hy41_indexer_pool_fp16(&d, ctx.stream));
  std::vector<half> got;
  CHECK_TRUE(download(d_out, got, G * DIM, ctx.stream), "pool download");

  float max_err = 0.0f;
  for (int g = 0; g < G; ++g) {
    float y[DIM];
    for (int d = 0; d < DIM; ++d) {
      float iv[KP], ig[KP];
      for (int k = 0; k < KP; ++k) {
        float sv = 0.0f, sg = 0.0f;
        for (int j = 0; j < DIM; ++j) {
          const float x = __half2float(ik[(g * KP + k) * DIM + j]);
          sv += x * wv[d * DIM + j];
          sg += x * wg[d * DIM + j];
        }
        iv[k] = sv;
        ig[k] = sg + ape[k * DIM + d];
      }
      float mx = std::max({ig[0], ig[1], ig[2], ig[3]});
      float den = 0.0f, p[KP];
      for (int k = 0; k < KP; ++k) {
        p[k] = std::exp(ig[k] - mx);
        den += p[k];
      }
      float acc = 0.0f;
      for (int k = 0; k < KP; ++k) acc += (p[k] / den) * iv[k];
      y[d] = acc;
    }
    float ss = 0.0f;
    for (int d = 0; d < DIM; ++d) ss += y[d] * y[d];
    const float inv = 1.0f / std::sqrt(ss / DIM + EPS);
    float yn[DIM];
    for (int d = 0; d < DIM; ++d) yn[d] = y[d] * inv * kn[d];
    const int pos = (START + g) * KP;
    for (int d = 0; d < 64; ++d) {
      const float ref = yn[d];
      const float gv = __half2float(got[g * DIM + d]);
      max_err = std::max(max_err, std::fabs(gv - ref));
      if (!near(gv, ref, 6e-3f, 6e-3f)) {
        std::fprintf(stderr, "[FAIL] pool g=%d d=%d got=%f ref=%f\n", g, d, gv,
                     ref);
        return false;
      }
    }
    for (int i = 0; i < 32; ++i) {
      const float y0 = yn[64 + 2 * i], y1 = yn[64 + 2 * i + 1];
      const float c = cs[pos * 64 + i], s = cs[pos * 64 + 32 + i];
      const float ref0 = y0 * c - y1 * s;
      const float ref1 = y0 * s + y1 * c;
      const float g0 = __half2float(got[g * DIM + 64 + 2 * i]);
      const float g1 = __half2float(got[g * DIM + 65 + 2 * i]);
      max_err = std::max({max_err, std::fabs(g0 - ref0), std::fabs(g1 - ref1)});
      if (!near(g0, ref0, 6e-3f, 6e-3f) || !near(g1, ref1, 6e-3f, 6e-3f)) {
        std::fprintf(stderr, "[FAIL] pool rope g=%d i=%d (%f,%f) vs (%f,%f)\n",
                     g, i, g0, g1, ref0, ref1);
        return false;
      }
    }
  }
  // G=0 is a valid no-op.
  d.num_groups = 0;
  d.pooled = nullptr;
  CHECK_OK(onecat_hy41_indexer_pool_fp16(&d, ctx.stream));
  std::printf("[PASS] indexer pool G=%d start=%d max_abs=%.5f\n", G, START,
              max_err);
  return true;
}

// ============================================================================
// 2. Score accumulation vs CPU reference
// ============================================================================
bool test_score(const Ctx& ctx) {
  constexpr int M = 5, N = 37, HEADS = 16;
  const float scale = 1.0f / std::sqrt(2048.0f);
  std::vector<float> hw(M * HEADS), tmp(M * N);
  for (auto& v : hw) v = randf(-0.5f, 0.5f);
  std::vector<float> ref(M * N, 0.0f);
  Buf d_tmp(ctx.sess, M * N * 4), d_hw(ctx.sess, M * HEADS * 4),
      d_scores(ctx.sess, M * N * 4);
  CHECK_TRUE(d_tmp.p && d_hw.p && d_scores.p, "score alloc");
  CHECK_TRUE(upload(d_hw, hw, ctx.stream), "score hw upload");
  for (int h = 0; h < HEADS; ++h) {
    for (int i = 0; i < M * N; ++i) tmp[i] = randf(-1.0f, 1.0f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        const float t = tmp[m * N + n];
        ref[m * N + n] += std::max(t, 0.0f) * hw[m * HEADS + h] * scale;
      }
    CHECK_TRUE(upload(d_tmp, tmp, ctx.stream), "score tmp upload");
    OnecatHy41IndexerScoreDesc d{};
    d.tmp = static_cast<const float*>(d_tmp.p);
    d.hw = static_cast<const float*>(d_hw.p);
    d.scores = static_cast<float*>(d_scores.p);
    d.m = M;
    d.n = N;
    d.head_index = h;
    d.hw_scale = scale;
    CHECK_OK(onecat_hy41_indexer_score_accum_fp32(&d, ctx.stream));
  }
  std::vector<float> got;
  CHECK_TRUE(download(d_scores, got, M * N, ctx.stream), "score download");
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i) {
    max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
    CHECK_TRUE(near(got[i], ref[i], 1e-4f, 1e-4f), "score mismatch");
  }
  std::printf("[PASS] indexer score_accum heads=%d max_abs=%.6f\n", HEADS,
              max_err);
  return true;
}

// Fused 16-head score epilogue vs legacy 16x score_accum (T<=8 decode/verify).
bool test_score_fused(const Ctx& ctx) {
  constexpr int HEADS = 16;
  const float scale = 1.0f / std::sqrt(2048.0f);
  bool all_ok = true;
  for (int T : {1, 3, 8}) {
    const int N = 4096;
    std::vector<float> hw(static_cast<size_t>(T) * HEADS);
    std::vector<float> tmp(static_cast<size_t>(T) * HEADS * N);
    for (auto& v : hw) v = randf(-0.5f, 0.5f);
    for (auto& v : tmp) v = randf(-1.0f, 1.0f);
    Buf d_tmp(ctx.sess, tmp.size() * 4), d_hw(ctx.sess, hw.size() * 4),
        d_legacy(ctx.sess, static_cast<size_t>(T) * N * 4),
        d_fused(ctx.sess, static_cast<size_t>(T) * N * 4),
        d_head(ctx.sess, static_cast<size_t>(T) * N * 4);
    CHECK_TRUE(d_tmp.p && d_hw.p && d_legacy.p && d_fused.p && d_head.p,
               "fused score alloc");
    CHECK_TRUE(upload(d_tmp, tmp, ctx.stream) && upload(d_hw, hw, ctx.stream),
               "fused score upload");
    for (int h = 0; h < HEADS; ++h) {
      std::vector<float> th(static_cast<size_t>(T) * N);
      for (int q = 0; q < T; ++q)
        for (int p = 0; p < N; ++p)
          th[static_cast<size_t>(q) * N + p] =
              tmp[(static_cast<size_t>(q) * HEADS + h) * N + p];
      CHECK_TRUE(upload(d_head, th, ctx.stream), "fused score head upload");
      OnecatHy41IndexerScoreDesc d{};
      d.tmp = static_cast<const float*>(d_head.p);
      d.hw = static_cast<const float*>(d_hw.p);
      d.scores = static_cast<float*>(d_legacy.p);
      d.m = T;
      d.n = N;
      d.head_index = h;
      d.hw_scale = scale;
      CHECK_OK(onecat_hy41_indexer_score_accum_fp32(&d, ctx.stream));
    }
    OnecatHy41IndexerScoreFusedDesc f{};
    f.tmp = static_cast<const float*>(d_tmp.p);
    f.hw = static_cast<const float*>(d_hw.p);
    f.scores = static_cast<float*>(d_fused.p);
    f.num_queries = T;
    f.n_pools = N;
    f.hw_scale = scale;
    CHECK_OK(onecat_hy41_indexer_score_fused_fp32(&f, ctx.stream));
    std::vector<float> a, b;
    CHECK_TRUE(download(d_legacy, a, static_cast<size_t>(T) * N, ctx.stream) &&
                   download(d_fused, b, static_cast<size_t>(T) * N, ctx.stream),
               "fused score download");
    float max_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
      max_err = std::max(max_err, std::fabs(a[i] - b[i]));
    const bool ok = max_err <= 1e-6f;
    std::printf("[%s] indexer score_fused T=%d N=%d max_abs=%.6g\n",
                ok ? "PASS" : "FAIL", T, N, max_err);
    if (!ok) ++g_failures;
    all_ok = all_ok && ok;
  }
  return all_ok;
}

// Fused H=16 FP16 HMMA884 score kernel vs CPU reference (no per-head tmp).
bool test_score_hmma(const Ctx& ctx) {
  constexpr int HEADS = 16, KD = 128;
  const float scale = 1.0f / std::sqrt(2048.0f);
  bool all_ok = true;
  struct Case { int T, N; };
  const Case cases[] = {{1, 1}, {1, 37}, {2, 128}, {3, 129}, {7, 300}};
  for (const Case& tc : cases) {
    const int T = tc.T, N = tc.N;
    std::vector<half> q(static_cast<size_t>(T) * HEADS * KD);
    std::vector<half> keys(static_cast<size_t>(N) * KD);
    std::vector<float> hw(static_cast<size_t>(T) * HEADS);
    for (auto& v : q) v = __float2half_rn(randf(-1.0f, 1.0f));
    for (auto& v : keys) v = __float2half_rn(randf(-1.0f, 1.0f));
    for (auto& v : hw) v = randf(-0.5f, 0.5f);
    Buf d_q(ctx.sess, q.size() * 2), d_keys(ctx.sess, keys.size() * 2),
        d_hw(ctx.sess, hw.size() * 4),
        d_scores(ctx.sess, static_cast<size_t>(T) * N * 4);
    CHECK_TRUE(d_q.p && d_keys.p && d_hw.p && d_scores.p, "hmma alloc");
    CHECK_TRUE(upload(d_q, q, ctx.stream) && upload(d_keys, keys, ctx.stream) &&
                   upload(d_hw, hw, ctx.stream),
               "hmma upload");
    OnecatHy41IndexerScoreHmmaDesc d{};
    d.q = d_q.p;
    d.keys = d_keys.p;
    d.hw = static_cast<const float*>(d_hw.p);
    d.scores = static_cast<float*>(d_scores.p);
    d.num_queries = T;
    d.n_pools = N;
    d.hw_scale = scale;
    CHECK_OK(onecat_hy41_indexer_score_hmma_fp16(&d, ctx.stream));
    std::vector<float> got;
    CHECK_TRUE(download(d_scores, got, static_cast<size_t>(T) * N, ctx.stream),
               "hmma download");
    float max_err = 0.0f, max_ref = 1e-6f;
    for (int t = 0; t < T; ++t) {
      for (int p = 0; p < N; ++p) {
        float ref = 0.0f;
        for (int h = 0; h < HEADS; ++h) {
          const half* qr = q.data() + (static_cast<size_t>(t) * HEADS + h) * KD;
          const half* kr = keys.data() + static_cast<size_t>(p) * KD;
          float dot = 0.0f;
          for (int k = 0; k < KD; ++k)
            dot += __half2float(qr[k]) * __half2float(kr[k]);
          ref += std::max(dot, 0.0f) * hw[static_cast<size_t>(t) * HEADS + h] *
                 scale;
        }
        const float g = got[static_cast<size_t>(t) * N + p];
        max_err = std::max(max_err, std::fabs(g - ref));
        max_ref = std::max(max_ref, std::fabs(ref));
        if (!near(g, ref, 2e-3f, 2e-3f)) {
          std::fprintf(stderr,
                       "[FAIL] hmma T=%d N=%d t=%d p=%d got=%f ref=%f\n", T,
                       N, t, p, g, ref);
          return false;
        }
      }
    }
    std::printf("[PASS] indexer score_hmma T=%d N=%d max_abs=%.6g max_ref=%.6g\n",
                T, N, max_err, max_ref);
    all_ok = all_ok && true;
  }
  return all_ok;
}

// CPU reference: select top k causal pools (tie lower index), emit sorted
// ascending token positions = selected pools' tokens then own tail g0..pos.
void cpu_select(const float* row, int n_pools, int pos, int max_sel,
                int n_top_pool, int kpool, std::vector<int32_t>& out) {
  const int n_causal = std::min(n_pools, pos / kpool);
  int k = std::min(n_top_pool, n_causal);
  const int g0 = (pos / kpool) * kpool;
  const int tail_n = std::min(pos - g0 + 1, max_sel);
  k = std::min(k, (max_sel - tail_n) / kpool);
  std::vector<int> pools(n_causal);
  for (int i = 0; i < n_causal; ++i) pools[i] = i;
  std::sort(pools.begin(), pools.end(), [&](int a, int b) {
    const float va = row[a], vb = row[b];
    if (va != vb) return va > vb;
    return a < b;
  });
  std::vector<uint8_t> sel(n_causal, 0);
  for (int i = 0; i < k; ++i) sel[pools[i]] = 1;
  out.clear();
  for (int p = 0; p < n_causal; ++p) {
    if (!sel[p]) continue;
    for (int t = 0; t < kpool && static_cast<int>(out.size()) < max_sel; ++t)
      out.push_back(p * kpool + t);
  }
  for (int t = g0; t <= pos && static_cast<int>(out.size()) < max_sel; ++t)
    out.push_back(t);
}

bool run_select_case(const Ctx& ctx, int n_pools,
                     const std::vector<int32_t>& positions,
                     const std::vector<float>& scores, bool force_ties,
                     const char* tag) {
  const int M = static_cast<int>(positions.size());
  const int MAX_SEL = 2048, N_TOP = 511, KP = 4;
  std::vector<float> sc = scores;
  if (force_ties) {
    // Row 0 (pos 2048): all 512 causal pools tie at 1.0 -> lower 511 selected.
    for (int p = 0; p < std::min(n_pools, 512); ++p) sc[p] = 1.0f;
    // Last row: tie at the top across several pools.
    const int m = M - 1;
    for (int p = 0; p < std::min(n_pools, 1024); ++p) {
      float& v = sc[m * n_pools + p];
      v = (p % 37 == 0) ? 3.0f : (0.25f * static_cast<float>(p % 13));
    }
  }
  Buf d_scores(ctx.sess,
               static_cast<size_t>(M) * std::max(n_pools, 1) * 4);
  Buf d_pos(ctx.sess, positions.size() * 4);
  Buf d_sel(ctx.sess, static_cast<size_t>(M) * MAX_SEL * 4);
  Buf d_cnt(ctx.sess, M * 4);
  CHECK_TRUE(d_scores.p && d_pos.p && d_sel.p && d_cnt.p, "select alloc");
  CHECK_TRUE(upload(d_scores, sc, ctx.stream) &&
                 upload(d_pos, positions, ctx.stream),
             "select upload");
  OnecatHy41IndexerSelectDesc d{};
  d.scores = static_cast<const float*>(d_scores.p);
  d.positions = static_cast<const int32_t*>(d_pos.p);
  d.sel_idx = static_cast<int32_t*>(d_sel.p);
  d.sel_count = static_cast<int32_t*>(d_cnt.p);
  d.num_queries = M;
  d.n_pools = n_pools;
  d.max_sel = MAX_SEL;
  d.n_top_pool = N_TOP;
  d.kpool = KP;
  CHECK_OK(onecat_hy41_indexer_select_fp16(&d, ctx.stream));
  std::vector<int32_t> got_sel, got_cnt;
  CHECK_TRUE(download(d_sel, got_sel, static_cast<size_t>(M) * MAX_SEL,
                      ctx.stream) &&
                 download(d_cnt, got_cnt, M, ctx.stream),
             "select download");
  for (int m = 0; m < M; ++m) {
    std::vector<int32_t> ref;
    cpu_select(sc.data() + static_cast<size_t>(m) * n_pools, n_pools,
               positions[m], MAX_SEL, N_TOP, KP, ref);
    CHECK_TRUE(got_cnt[m] == static_cast<int32_t>(ref.size()),
               "select count mismatch");
    CHECK_TRUE(got_cnt[m] <= MAX_SEL, "select count > max_sel");
    const int32_t* row = got_sel.data() + static_cast<size_t>(m) * MAX_SEL;
    for (size_t i = 0; i < ref.size(); ++i) {
      if (row[i] != ref[i]) {
        std::fprintf(stderr,
                     "[FAIL] select %s m=%d pos=%d i=%zu got=%d ref=%d cnt=%d\n",
                     tag, m, positions[m], i, row[i], ref[i], got_cnt[m]);
        ++g_failures;
        return false;
      }
      if (i > 0 && row[i] <= row[i - 1]) {
        std::fprintf(stderr, "[FAIL] select %s m=%d not sorted at i=%zu\n", tag,
                     m, i);
        ++g_failures;
        return false;
      }
    }
    for (int i = static_cast<int>(ref.size()); i < MAX_SEL; ++i) {
      if (row[i] != -1) {
        std::fprintf(stderr, "[FAIL] select %s m=%d pad i=%d got=%d\n", tag, m,
                     i, row[i]);
        ++g_failures;
        return false;
      }
    }
    if (positions[m] < 2048 && n_pools >= positions[m] / 4) {
      if (got_cnt[m] != positions[m] + 1) {
        std::fprintf(stderr,
                     "[FAIL] select %s m=%d pos=%d count=%d want=%d\n", tag, m,
                     positions[m], got_cnt[m], positions[m] + 1);
        ++g_failures;
        return false;
      }
      for (int i = 0; i <= positions[m]; ++i)
        CHECK_TRUE(row[i] == i, "pos<2048 sel_idx != 0..pos");
    }
  }
  return true;
}

bool test_select(const Ctx& ctx) {
  // Case A: T=4096 context (n_pools=1024), boundary positions incl. 2048/2049.
  {
    const int M = 10, N = 1024;
    std::vector<float> sc(M * N);
    for (auto& v : sc) v = randf(0.0f, 1.0f);
    std::vector<int32_t> pos = {0, 1, 3, 4, 7, 16, 2047, 2048, 2049, 4095};
    if (!run_select_case(ctx, N, pos, sc, true, "T4096")) return false;
  }
  // Case B: 8192 context (n_pools=2048, 2049 pools to cover pos 8191).
  {
    const int M = 4, N = 2050;
    std::vector<float> sc(M * N);
    for (auto& v : sc) v = randf(0.0f, 1.0f);
    std::vector<int32_t> pos = {2048, 4096, 6000, 8191};
    if (!run_select_case(ctx, N, pos, sc, true, "T8192")) return false;
  }
  // Case C: n_pools=0 (no completed pools): own tail only.
  {
    const int N = 0;
    std::vector<float> sc;  // scores unused
    std::vector<int32_t> pos = {0, 2, 5};
    if (!run_select_case(ctx, N, pos, sc, false, "N0")) return false;
  }
  std::printf("[PASS] indexer select T4096/T8192/N0 (top-511, sorted, tail, ties, pad)\n");
  return true;
}

// Radix-select edge cases: all-equal, signed zeros, infinities, NaN scores
// (excluded), fewer finite scores than k, and large 16K-pool rows + decode
// latency at 2K/8K/16K/60K contexts.
bool run_select_custom(const Ctx& ctx, int n_pools,
                       const std::vector<int32_t>& positions,
                       const std::vector<float>& scores,
                       const std::vector<std::vector<int32_t>>& expected,
                       const char* tag) {
  const int M = static_cast<int>(positions.size());
  const int MAX_SEL = 2048, N_TOP = 511, KP = 4;
  Buf d_scores(ctx.sess, static_cast<size_t>(M) * std::max(n_pools, 1) * 4);
  Buf d_pos(ctx.sess, positions.size() * 4);
  Buf d_sel(ctx.sess, static_cast<size_t>(M) * MAX_SEL * 4);
  Buf d_cnt(ctx.sess, M * 4);
  CHECK_TRUE(d_scores.p && d_pos.p && d_sel.p && d_cnt.p, "custom alloc");
  CHECK_TRUE(upload(d_scores, scores, ctx.stream) &&
                 upload(d_pos, positions, ctx.stream),
             "custom upload");
  OnecatHy41IndexerSelectDesc d{};
  d.scores = static_cast<const float*>(d_scores.p);
  d.positions = static_cast<const int32_t*>(d_pos.p);
  d.sel_idx = static_cast<int32_t*>(d_sel.p);
  d.sel_count = static_cast<int32_t*>(d_cnt.p);
  d.num_queries = M;
  d.n_pools = n_pools;
  d.max_sel = MAX_SEL;
  d.n_top_pool = N_TOP;
  d.kpool = KP;
  CHECK_OK(onecat_hy41_indexer_select_fp16(&d, ctx.stream));
  std::vector<int32_t> got_sel, got_cnt;
  CHECK_TRUE(download(d_sel, got_sel, static_cast<size_t>(M) * MAX_SEL,
                      ctx.stream) &&
                 download(d_cnt, got_cnt, M, ctx.stream),
             "custom download");
  for (int m = 0; m < M; ++m) {
    const auto& ref = expected[m];
    if (got_cnt[m] != static_cast<int32_t>(ref.size())) {
      std::fprintf(stderr, "[FAIL] %s m=%d count got=%d ref=%zu\n", tag, m,
                   got_cnt[m], ref.size());
      ++g_failures;
      return false;
    }
    const int32_t* row = got_sel.data() + static_cast<size_t>(m) * MAX_SEL;
    for (size_t i = 0; i < ref.size(); ++i) {
      if (row[i] != ref[i]) {
        std::fprintf(stderr, "[FAIL] %s m=%d i=%zu got=%d ref=%d\n", tag, m, i,
                     row[i], ref[i]);
        ++g_failures;
        return false;
      }
    }
    for (int i = static_cast<int>(ref.size()); i < MAX_SEL; ++i) {
      if (row[i] != -1) {
        std::fprintf(stderr, "[FAIL] %s m=%d pad i=%d got=%d\n", tag, m, i,
                     row[i]);
        ++g_failures;
        return false;
      }
    }
  }
  return true;
}

bool test_select_edges(const Ctx& ctx) {
  // All-equal scores: lower pool ids win, output ascending.
  {
    const int N = 1024, M = 1;
    std::vector<float> sc(N, 2.5f);
    std::vector<int32_t> pos = {4095};
    if (!run_select_case(ctx, N, pos, sc, true, "all-equal")) return false;
  }
  // Special finite values incl. -inf, +-0.0 and extremes.
  {
    const int N = 600, M = 2;
    const float vals[8] = {-INFINITY, -0.0f, 0.0f, -1e30f,
                           1e30f,     -1.0f, 1.0f, 0.5f};
    std::vector<float> sc(static_cast<size_t>(M) * N);
    for (size_t i = 0; i < sc.size(); ++i) sc[i] = vals[i % 8];
    std::vector<int32_t> pos = {4095, 2399};
    if (!run_select_case(ctx, N, pos, sc, false, "special-vals")) return false;
  }
  // All -inf scores: every causal pool selected via lower-id ties.
  {
    const int N = 64, M = 1;
    std::vector<float> sc(N, -INFINITY);
    std::vector<int32_t> pos = {255};
    if (!run_select_case(ctx, N, pos, sc, false, "all-neginf")) return false;
  }
  // NaN scores are excluded; -inf is still selectable; fewer finite than k.
  {
    const int N = 64, M = 4, MAX_SEL = 2048;
    const float NaN = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> sc(static_cast<size_t>(M) * N, NaN);
    auto set = [&](int m, int p, float v) { sc[m * N + p] = v; };
    set(0, 5, 1.0f); set(0, 10, 3.0f); set(0, 20, -INFINITY); set(0, 42, 2.0f);
    set(1, 1, 3.0f); set(1, 7, 1.0f); set(1, 9, 1.0f); set(1, 30, 1.0f);
    set(1, 50, 2.0f);
    // rows 2,3 remain all-NaN.
    std::vector<int32_t> pos = {255, 255, 255, 255};
    std::vector<std::vector<int32_t>> exp(4);
    auto append = [&](int m, const std::vector<int>& pools) {
      for (int p : pools)
        for (int t = 0; t < 4; ++t) exp[m].push_back(p * 4 + t);
      for (int t = 252; t <= 255; ++t) exp[m].push_back(t);
      (void)MAX_SEL;
    };
    append(0, {5, 10, 20, 42});
    append(1, {1, 7, 9, 30, 50});
    append(2, {});
    append(3, {});
    if (!run_select_custom(ctx, N, pos, sc, exp, "nan-scores")) return false;
  }
  // Large 16K-pool row (position 65535): exact match vs CPU sort.
  {
    const int N = 16384, M = 1;
    std::vector<float> sc(N);
    for (auto& v : sc) v = randf(-2.0f, 2.0f);
    std::vector<int32_t> pos = {65535};
    if (!run_select_case(ctx, N, pos, sc, false, "16k-pools")) return false;
  }
  std::printf(
      "[PASS] indexer select edges (all-equal, -inf/+-0/NaN, fewer-finite, 16K pools)\n");

  // Decode-shaped select latency at 2K/8K/16K/60K contexts (T=1 query).
  for (int N : {512, 2048, 4096, 15360}) {
    std::vector<float> sc(N);
    for (auto& v : sc) v = randf(-1.0f, 1.0f);
    std::vector<int32_t> pos = {N * 4 - 1};
    Buf dsc(ctx.sess, static_cast<size_t>(N) * 4), dpos(ctx.sess, 4),
        dsel(ctx.sess, 2048 * 4), dcnt(ctx.sess, 4);
    CHECK_TRUE(upload(dsc, sc, ctx.stream) && upload(dpos, pos, ctx.stream),
               "select perf upload");
    OnecatHy41IndexerSelectDesc d{};
    d.scores = static_cast<const float*>(dsc.p);
    d.positions = static_cast<const int32_t*>(dpos.p);
    d.sel_idx = static_cast<int32_t*>(dsel.p);
    d.sel_count = static_cast<int32_t*>(dcnt.p);
    d.num_queries = 1;
    d.n_pools = N;
    d.max_sel = 2048;
    d.n_top_pool = 511;
    d.kpool = 4;
    for (int w = 0; w < 20; ++w)
      if (onecat_hy41_indexer_select_fp16(&d, ctx.stream) != ONECAT_OK)
        return false;
    onecat_stream_sync(ctx.stream);
    const int iters = N <= 4096 ? 200 : 100;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
      if (onecat_hy41_indexer_select_fp16(&d, ctx.stream) != ONECAT_OK)
        return false;
    onecat_stream_sync(ctx.stream);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("[PERF] indexer select T=1 n_pools=%5d pos=%6d: %.4f ms/call\n",
                N, pos[0], ms);
  }
  return true;
}

// ============================================================================
// 4. Sparse KV gather
// ============================================================================
bool test_kv_sparse(const Ctx& ctx) {
  constexpr int ROW = 576, SLOTS = 16;
  std::vector<half> cache(SLOTS * ROW);
  for (auto& v : cache) v = __float2half_rn(randf(-2.0f, 2.0f));
  std::vector<int32_t> bt = {3, 1, 5, 0, 2, 5};  // phys 5 -> slots 20..23 invalid
  std::vector<int32_t> pos = {0, 3, 7, 8, 15, -1, 20, 6, 1};
  const int count = static_cast<int>(pos.size());
  const int BS = 4;
  Buf d_cache(ctx.sess, cache.size() * 2), d_bt(ctx.sess, bt.size() * 4),
      d_pos(ctx.sess, pos.size() * 4), d_out(ctx.sess, count * ROW * 2);
  CHECK_TRUE(d_cache.p && d_bt.p && d_pos.p && d_out.p, "kv sparse alloc");
  CHECK_TRUE(upload(d_cache, cache, ctx.stream) &&
                 upload(d_bt, bt, ctx.stream) && upload(d_pos, pos, ctx.stream),
             "kv sparse upload");
  OnecatHy41KvGatherSparseDesc d{};
  d.cache = d_cache.p;
  d.block_table = static_cast<const int32_t*>(d_bt.p);
  d.positions = static_cast<const int32_t*>(d_pos.p);
  d.out = d_out.p;
  d.count = count;
  d.block_size = BS;
  d.num_slots = SLOTS;
  CHECK_OK(onecat_hy41_kv_gather_sparse_fp16(&d, ctx.stream));
  std::vector<half> got;
  CHECK_TRUE(download(d_out, got, count * ROW, ctx.stream), "kv sparse download");
  for (int j = 0; j < count; ++j) {
    int32_t slot = -1;
    if (pos[j] >= 0) {
      const int blk = pos[j] / BS;
      const int phys = bt[blk];
      slot = phys * BS + (pos[j] % BS);
      if (phys < 0 || slot < 0 || slot >= SLOTS) slot = -1;
    }
    for (int i = 0; i < ROW; ++i) {
      const float ref = (slot >= 0) ? __half2float(cache[slot * ROW + i]) : 0.0f;
      const float g = __half2float(got[j * ROW + i]);
      if (g != ref) {
        std::fprintf(stderr, "[FAIL] kv sparse j=%d pos=%d i=%d got=%f ref=%f\n",
                     j, pos[j], i, g, ref);
        ++g_failures;
        return false;
      }
    }
  }
  d.count = 0;
  d.out = nullptr;
  CHECK_OK(onecat_hy41_kv_gather_sparse_fp16(&d, ctx.stream));
  std::printf("[PASS] kv gather sparse (paged rows, invalid slots zero)\n");
  return true;
}

}  // namespace

int main() {
  Ctx ctx;
  if (onecat_session_create(0, &ctx.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  ctx.stream = onecat_session_compute_stream(ctx.sess);
  bool ok = true;
  ok = test_pool(ctx) && ok;
  ok = test_score(ctx) && ok;
  ok = test_score_fused(ctx) && ok;
  ok = test_score_hmma(ctx) && ok;
  ok = test_select(ctx) && ok;
  ok = test_select_edges(ctx) && ok;
  ok = test_kv_sparse(ctx) && ok;
  onecat_session_sync(ctx.sess);
  onecat_session_destroy(ctx.sess);
  if (!ok || g_failures != 0) {
    std::printf("test_hy41_indexer: FAIL (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("test_hy41_indexer: PASS\n");
  return 0;
}
