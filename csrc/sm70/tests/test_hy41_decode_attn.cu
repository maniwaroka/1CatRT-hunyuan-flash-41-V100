// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Fast small-query (decode) MLA sink attention test:
//   - correctness of the <=8 token split-K decode path (auto-dispatched inside
//     `onecat_mla_sink_attn_fp16`) via A/B against the legacy warp-per-(token,
//     head) scalar kernel, forced by padding the reference batch to 9 tokens
//     (rows 1..8 duplicated; row r<T must match the T-row fast output).
//   - covers causal, SWA window, k_pos_offset, ring wrap, explicit q_positions,
//     compact gathered sparse (iota + device sel_count), absolute shuffled
//     sparse lists, gate epilogue, zero/one/small counts and T=4 verify rows.
//   - timings for decode-shaped DSA sparse2048 (H=8), SWA window512 (H=16) and
//     causal-2048 (H=16) plus projected attention layer total.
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
#include <random>
#include <set>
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

struct SessGuard {
  OnecatSession s = nullptr;
  ~SessGuard() {
    if (s != nullptr) {
      onecat_session_sync(s);
      onecat_session_destroy(s);
    }
  }
};

template <typename T>
bool upload(const Buf& b, const std::vector<T>& v, OnecatStream st) {
  return v.empty() ||
         onecat_memcpy_h2d_async(b.p, v.data(), v.size() * sizeof(T), st) ==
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

std::mt19937 g_rng(9001);
float randf(float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}
std::vector<half> rand_half(size_t n, float lo, float hi) {
  std::vector<half> v(n);
  for (auto& x : v) x = __float2half_rn(randf(lo, hi));
  return v;
}

struct DecCase {
  const char* tag;
  int T, H, kv_len;
  int k_pos_offset, ring_len, window, mask_mode;
  bool use_gate;
  bool explicit_qpos;
  std::vector<int32_t> qpos;      // T entries when explicit_qpos
  std::vector<int32_t> sel_idx;   // T * sel_stride when mode2
  std::vector<int32_t> sel_count; // T entries when mode2
  int sel_stride = 0;
};

std::vector<int32_t> sorted_sample(int lo, int hi, int count, bool unique) {
  std::vector<int32_t> out;
  if (count <= 0 || hi < lo) return out;
  std::vector<int32_t> all;
  all.reserve(static_cast<size_t>(hi - lo + 1));
  for (int p = lo; p <= hi; ++p) all.push_back(p);
  if (count >= static_cast<int>(all.size())) {
    out = all;
    return out;
  }
  std::shuffle(all.begin(), all.end(), g_rng);
  out.assign(all.begin(), all.begin() + count);
  std::sort(out.begin(), out.end());
  if (!unique) {
    std::sort(out.begin(), out.end());
  }
  return out;
}

bool run_case(const DecCase& c) {
  constexpr int QD = 256;
  constexpr int kRefT = 9;  // > 8 forces the legacy scalar path
  SessGuard guard;
  if (onecat_session_create(0, &guard.s) != ONECAT_OK) return false;
  OnecatSession sess = guard.s;
  OnecatStream st = onecat_session_compute_stream(sess);

  const size_t qn = static_cast<size_t>(c.T) * c.H * QD;
  auto q = rand_half(qn, -0.5f, 0.5f);
  auto kv = rand_half(static_cast<size_t>(c.kv_len) * c.H * 448, -0.5f, 0.5f);
  auto kpe = rand_half(static_cast<size_t>(c.kv_len) * 64, -0.5f, 0.5f);
  std::vector<float> sink(c.H);
  for (auto& v : sink) v = randf(-1.0f, 1.0f);
  auto gate = rand_half(qn, -1.0f, 1.0f);

  std::vector<int32_t> qpos_fast = c.qpos;
  std::vector<int32_t> qpos_ref(kRefT);
  if (c.mask_mode == 0) {
    for (int t = 0; t < kRefT; ++t) {
      const int r = t % c.T;
      qpos_ref[t] = c.explicit_qpos
                        ? c.qpos[r]
                        : (c.k_pos_offset + c.kv_len - c.T + r);
    }
  }

  std::vector<int32_t> sel_idx_ref, sel_count_ref;
  if (c.mask_mode == 2) {
    sel_idx_ref.assign(static_cast<size_t>(kRefT) * c.sel_stride, -1);
    sel_count_ref.resize(kRefT);
    for (int t = 0; t < kRefT; ++t) {
      const int r = t % c.T;
      sel_count_ref[t] = c.sel_count[r];
      std::copy_n(c.sel_idx.begin() + static_cast<size_t>(r) * c.sel_stride,
                  c.sel_stride,
                  sel_idx_ref.begin() + static_cast<size_t>(t) * c.sel_stride);
    }
  }

  const size_t qn_ref = static_cast<size_t>(kRefT) * c.H * QD;
  std::vector<half> q_ref(qn_ref), gate_ref(qn_ref);
  for (int t = 0; t < kRefT; ++t) {
    const int r = t % c.T;
    std::copy_n(q.begin() + static_cast<size_t>(r) * c.H * QD, c.H * QD,
                q_ref.begin() + static_cast<size_t>(t) * c.H * QD);
    std::copy_n(gate.begin() + static_cast<size_t>(r) * c.H * QD, c.H * QD,
                gate_ref.begin() + static_cast<size_t>(t) * c.H * QD);
  }

  Buf dq(sess, q.size() * 2), dkv(sess, kv.size() * 2), dkpe(sess, kpe.size() * 2);
  Buf dsink(sess, sink.size() * 4), dgate(sess, gate.size() * 2);
  Buf dout_fast(sess, qn * 2);
  Buf dq_ref(sess, q_ref.size() * 2), dgate_ref(sess, gate_ref.size() * 2),
      dout_ref(sess, qn_ref * 2);
  Buf dqpos_fast(sess, std::max<size_t>(1, qpos_fast.size()) * 4);
  Buf dqpos_ref(sess, std::max<size_t>(1, qpos_ref.size()) * 4);
  Buf dsel_fast(sess, c.mask_mode == 2 ? c.sel_idx.size() * 4 : 4);
  Buf dcnt_fast(sess, c.mask_mode == 2 ? c.sel_count.size() * 4 : 4);
  Buf dsel_ref(sess, c.mask_mode == 2 ? sel_idx_ref.size() * 4 : 4);
  Buf dcnt_ref(sess, c.mask_mode == 2 ? sel_count_ref.size() * 4 : 4);
  if (!dq.p || !dkv.p || !dkpe.p || !dsink.p || !dgate.p || !dout_fast.p ||
      !dq_ref.p || !dgate_ref.p || !dout_ref.p || !dqpos_fast.p ||
      !dqpos_ref.p || !dsel_fast.p || !dcnt_fast.p || !dsel_ref.p ||
      !dcnt_ref.p) {
    std::fprintf(stderr, "[FAIL] %s alloc\n", c.tag);
    return false;
  }

  upload(dq, q, st);
  upload(dkv, kv, st);
  upload(dkpe, kpe, st);
  upload(dsink, sink, st);
  if (c.use_gate) upload(dgate, gate, st);
  upload(dq_ref, q_ref, st);
  if (c.use_gate) upload(dgate_ref, gate_ref, st);
  if (c.explicit_qpos) upload(dqpos_fast, qpos_fast, st);
  if (c.mask_mode == 0) upload(dqpos_ref, qpos_ref, st);
  if (c.mask_mode == 2) {
    upload(dsel_fast, c.sel_idx, st);
    upload(dcnt_fast, c.sel_count, st);
    upload(dsel_ref, sel_idx_ref, st);
    upload(dcnt_ref, sel_count_ref, st);
  }

  auto make_desc = [&](int T, void* qp, void* op, void* qposp, void* selp,
                       void* cntp, void* gatep) {
    OnecatMlaSinkAttnDesc d{};
    d.q = qp;
    d.kv_b = dkv.p;
    d.k_pe = dkpe.p;
    d.sink = static_cast<const float*>(dsink.p);
    d.gate_logits = gatep;
    d.out = op;
    d.q_positions = static_cast<const int32_t*>(qposp);
    d.sel_idx = static_cast<const int32_t*>(selp);
    d.sel_count = static_cast<const int32_t*>(cntp);
    d.num_tokens = T;
    d.num_heads = c.H;
    d.kv_len = c.kv_len;
    d.sel_stride = c.sel_stride;
    d.qk_nope_dim = 192;
    d.qk_rope_dim = 64;
    d.v_head_dim = 256;
    d.k_pos_offset = c.k_pos_offset;
    d.ring_len = c.ring_len;
    d.window = c.window;
    d.mask_mode = c.mask_mode;
    d.scale = 0.0625f;
    return d;
  };

  // Fast path (T <= 8): one cat: split-K decode kernel per (head, token).
  OnecatMlaSinkAttnDesc df = make_desc(
      c.T, dq.p, dout_fast.p, c.explicit_qpos ? dqpos_fast.p : nullptr,
      c.mask_mode == 2 ? dsel_fast.p : nullptr,
      c.mask_mode == 2 ? dcnt_fast.p : nullptr,
      c.use_gate ? dgate.p : nullptr);
  OnecatStatus sst = onecat_mla_sink_attn_fp16(&df, st);
  // Legacy scalar reference (9 tokens -> warp-per-(token, head) path).
  OnecatMlaSinkAttnDesc dr = make_desc(
      kRefT, dq_ref.p, dout_ref.p,
      c.mask_mode == 0 ? dqpos_ref.p : nullptr,
      c.mask_mode == 2 ? dsel_ref.p : nullptr,
      c.mask_mode == 2 ? dcnt_ref.p : nullptr,
      c.use_gate ? dgate_ref.p : nullptr);
  OnecatStatus rst = onecat_mla_sink_attn_fp16(&dr, st);
  if (sst != ONECAT_OK || rst != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] %s status fast=%d scalar=%d (%s)\n", c.tag,
                 (int)sst, (int)rst, onecat_last_error());
    ++g_failures;
    return false;
  }
  std::vector<half> a, b;
  download(dout_fast, a, qn, st);
  download(dout_ref, b, qn_ref, st);
  float max_abs = 0.0f, max_ref = 0.0f;
  for (int t = 0; t < c.T; ++t) {
    for (int h = 0; h < c.H; ++h) {
      for (int d = 0; d < QD; ++d) {
        const size_t i = (static_cast<size_t>(t) * c.H + h) * QD + d;
        const float va = __half2float(a[i]), vr = __half2float(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vr)) {
          std::fprintf(stderr, "[FAIL] %s non-finite at row=%d head=%d dim=%d (%f/%f)\n",
                       c.tag, t, h, d, va, vr);
          ++g_failures;
          return false;
        }
        max_abs = std::max(max_abs, std::fabs(va - vr));
        max_ref = std::max(max_ref, std::fabs(vr));
      }
    }
  }
  const bool ok = max_abs <= 2e-3f + 2e-3f * max_ref;
  std::printf("[%s] %-20s T=%d H=%d kv=%d koff=%d ring=%d win=%d mode=%d "
              "gate=%d max_abs=%.6f (ref max %.3f)\n",
              ok ? "PASS" : "FAIL", c.tag, c.T, c.H, c.kv_len,
              c.k_pos_offset, c.ring_len, c.window, c.mask_mode,
              (int)c.use_gate, max_abs, max_ref);
  if (!ok) ++g_failures;
  return ok;
}

bool run_perf() {
  constexpr int QD = 256;
  SessGuard guard;
  if (onecat_session_create(0, &guard.s) != ONECAT_OK) return false;
  OnecatSession sess = guard.s;
  OnecatStream st = onecat_session_compute_stream(sess);

  auto bench = [&](const char* tag, int H, int kv_len, int k_pos_offset,
                   int window, int mask_mode, int sel_count, int iters) {
    const int T = 1;
    const int sel_stride = mask_mode == 2 ? 2048 : 0;
    const size_t qn = static_cast<size_t>(H) * QD;
    auto q = rand_half(qn, -0.5f, 0.5f);
    auto kv = rand_half(static_cast<size_t>(kv_len) * H * 448, -0.5f, 0.5f);
    auto kpe = rand_half(static_cast<size_t>(kv_len) * 64, -0.5f, 0.5f);
    std::vector<float> sink(H, 0.1f);
    auto gate = rand_half(qn, -1.0f, 1.0f);
    std::vector<int32_t> iota(2048);
    for (int i = 0; i < 2048; ++i) iota[i] = i;
    std::vector<int32_t> cnt(1, sel_count);
    Buf dq(sess, q.size() * 2), dkv(sess, kv.size() * 2), dkpe(sess, kpe.size() * 2);
    Buf dsink(sess, sink.size() * 4), dgate(sess, gate.size() * 2), dout(sess, qn * 2);
    Buf dsel(sess, mask_mode == 2 ? iota.size() * 4 : 4);
    Buf dcnt(sess, 4);
    upload(dq, q, st);
    upload(dkv, kv, st);
    upload(dkpe, kpe, st);
    upload(dsink, sink, st);
    upload(dgate, gate, st);
    if (mask_mode == 2) {
      upload(dsel, iota, st);
      upload(dcnt, cnt, st);
    }
    OnecatMlaSinkAttnDesc d{};
    d.q = dq.p;
    d.kv_b = dkv.p;
    d.k_pe = dkpe.p;
    d.sink = static_cast<const float*>(dsink.p);
    d.gate_logits = dgate.p;
    d.out = dout.p;
    d.sel_idx = mask_mode == 2 ? static_cast<const int32_t*>(dsel.p) : nullptr;
    d.sel_count = mask_mode == 2 ? static_cast<const int32_t*>(dcnt.p) : nullptr;
    d.num_tokens = T;
    d.num_heads = H;
    d.kv_len = kv_len;
    d.sel_stride = sel_stride;
    d.qk_nope_dim = 192;
    d.qk_rope_dim = 64;
    d.v_head_dim = 256;
    d.k_pos_offset = k_pos_offset;
    d.ring_len = 0;
    d.window = window;
    d.mask_mode = mask_mode;
    d.scale = 0.0625f;
    for (int w = 0; w < 5; ++w)
      if (onecat_mla_sink_attn_fp16(&d, st) != ONECAT_OK) return 0.0;
    onecat_stream_sync(st);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      if (onecat_mla_sink_attn_fp16(&d, st) != ONECAT_OK) return 0.0;
    }
    onecat_stream_sync(st);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("[PERF] %-18s T=1 H=%d kv=%d koff=%d win=%d mode=%d cnt=%d: "
                "%.4f ms/call\n",
                tag, H, kv_len, k_pos_offset, window, mask_mode, sel_count, ms);
    return ms;
  };

  const double dsa = bench("dsa-sparse-2048", 8, 2048, 0, 0, 2, 2045, 60);
  const double swa = bench("swa-window-512", 16, 512, 1536, 512, 0, 0, 120);
  const double causal = bench("dsa-causal-2048", 16, 2048, 0, 0, 0, 0, 120);
  if (dsa > 0.0 && swa > 0.0) {
    const double proj = 12.0 * dsa + 30.0 * swa;
    std::printf("[PERF] projected layer attention (12 DSA sparse + 30 SWA): "
                "%.3f ms (causal-2048 %.4f ms)\n",
                proj, causal);
  }
  return true;
}

}  // namespace

int main() {
  bool ok = true;

  // ---- causal / window / offset / ring (mask_mode 0) ----
  {
    DecCase c{};
    c.tag = "causal-130";
    c.T = 1; c.H = 8; c.kv_len = 130;
    c.use_gate = true; c.explicit_qpos = false;
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "causal-2048";
    c.T = 1; c.H = 16; c.kv_len = 2048;
    c.use_gate = true; c.explicit_qpos = false;
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "causal-explicit";
    c.T = 1; c.H = 8; c.kv_len = 300;
    c.use_gate = false; c.explicit_qpos = true;
    c.qpos = {250};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "swa-512";
    c.T = 1; c.H = 16; c.kv_len = 512; c.k_pos_offset = 1536; c.window = 512;
    c.use_gate = true; c.explicit_qpos = true;
    c.qpos = {2047};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "swa-null-qpos";
    c.T = 1; c.H = 8; c.kv_len = 800; c.k_pos_offset = 1000; c.window = 64;
    c.use_gate = true; c.explicit_qpos = false;
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "swa-window-mid";
    c.T = 1; c.H = 8; c.kv_len = 800; c.k_pos_offset = 1000; c.window = 512;
    c.use_gate = false; c.explicit_qpos = true;
    c.qpos = {1500};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "ring-wrap";
    c.T = 1; c.H = 8; c.kv_len = 256; c.k_pos_offset = 100;
    c.ring_len = 256; c.window = 100;
    c.use_gate = true; c.explicit_qpos = true;
    c.qpos = {300};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "ring-koff-wrap";
    c.T = 1; c.H = 8; c.kv_len = 64; c.k_pos_offset = 50; c.ring_len = 64;
    c.use_gate = true; c.explicit_qpos = true;
    c.qpos = {100};
    ok = run_case(c) && ok;
  }

  // ---- compact gathered sparse decode: iota list + device sel_count ----
  {
    DecCase c{};
    c.tag = "sparse-compact-2045";
    c.T = 1; c.H = 8; c.kv_len = 2048;
    c.mask_mode = 2; c.sel_stride = 2048; c.use_gate = true;
    c.sel_idx.resize(2048);
    for (int i = 0; i < 2048; ++i) c.sel_idx[i] = i;
    c.sel_count = {2045};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "sparse-compact-511";
    c.T = 1; c.H = 8; c.kv_len = 2048;
    c.mask_mode = 2; c.sel_stride = 2048; c.use_gate = true;
    c.sel_idx.resize(2048);
    for (int i = 0; i < 2048; ++i) c.sel_idx[i] = i;
    c.sel_count = {511};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "sparse-compact-1";
    c.T = 1; c.H = 8; c.kv_len = 2048;
    c.mask_mode = 2; c.sel_stride = 2048; c.use_gate = false;
    c.sel_idx.resize(2048);
    for (int i = 0; i < 2048; ++i) c.sel_idx[i] = i;
    c.sel_count = {1};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "sparse-compact-0";
    c.T = 1; c.H = 8; c.kv_len = 2048;
    c.mask_mode = 2; c.sel_stride = 2048; c.use_gate = true;
    c.sel_idx.resize(2048);
    for (int i = 0; i < 2048; ++i) c.sel_idx[i] = i;
    c.sel_count = {0};
    ok = run_case(c) && ok;
  }

  // ---- absolute shuffled sparse lists ----
  {
    DecCase c{};
    c.tag = "sparse-abs-2048";
    c.T = 1; c.H = 8; c.kv_len = 4096;
    c.mask_mode = 2; c.sel_stride = 2048; c.use_gate = true;
    const auto row = sorted_sample(0, 4095, 2048, true);
    c.sel_idx = row;
    c.sel_count = {static_cast<int32_t>(row.size())};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "sparse-abs-offset";
    c.T = 1; c.H = 8; c.kv_len = 1024; c.k_pos_offset = 300;
    c.mask_mode = 2; c.sel_stride = 256; c.use_gate = false;
    const auto row = sorted_sample(300, 300 + 1023, 200, true);
    c.sel_idx = row;
    c.sel_count = {static_cast<int32_t>(row.size())};
    ok = run_case(c) && ok;
  }

  // ---- multi-token small-query fast path (T=4 vs scalar T=9 rows) ----
  {
    DecCase c{};
    c.tag = "causal-t4";
    c.T = 4; c.H = 8; c.kv_len = 260; c.k_pos_offset = 20; c.window = 64;
    c.use_gate = true; c.explicit_qpos = false;
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "causal-t4-explicit";
    c.T = 4; c.H = 16; c.kv_len = 500;
    c.use_gate = true; c.explicit_qpos = true;
    c.qpos = {499, 499, 300, 100};
    ok = run_case(c) && ok;
  }
  {
    DecCase c{};
    c.tag = "sparse-t4";
    c.T = 4; c.H = 8; c.kv_len = 300;
    c.mask_mode = 2; c.sel_stride = 128; c.use_gate = true;
    const int sel_counts[4] = {128, 5, 0, 77};
    c.sel_idx.assign(static_cast<size_t>(c.T) * c.sel_stride, -1);
    c.sel_count.assign(sel_counts, sel_counts + 4);
    for (int r = 0; r < c.T; ++r) {
      auto row = sorted_sample(0, 299, sel_counts[r], true);
      std::copy(row.begin(), row.end(),
                c.sel_idx.begin() + static_cast<size_t>(r) * c.sel_stride);
    }
    ok = run_case(c) && ok;
  }

  if (ok) {
    if (!run_perf()) ok = false;
  }
  std::printf("test_hy41_decode_attn: %s (%d failures)\n",
              ok ? "PASS" : "FAIL", g_failures);
  return ok ? 0 : 1;
}
