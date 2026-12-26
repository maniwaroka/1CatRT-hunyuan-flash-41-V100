// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Tiled WMMA prefill MLA sink attention test + benchmark:
//   - correctness vs the scalar `onecat_mla_sink_attn_fp16` for causal, SWA
//     window (with k_pos_offset), ring_len, explicit sparse selection lists
//     (mask_mode 2), gate epilogue, tail rows and T=1.
//   - timing at T=2048 (H=8 causal DSA-like, H=16 window512 SWA-like) and
//     T=4096 (H=8 sparse selection) on the V100.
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
#include <string>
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

std::mt19937 g_rng(4242);
float randf(float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}
std::vector<half> rand_half(size_t n, float lo, float hi) {
  std::vector<half> v(n);
  for (auto& x : v) x = __float2half_rn(randf(lo, hi));
  return v;
}

struct AttnCase {
  int T, H, kv_len;
  int k_pos_offset, ring_len, window, mask_mode;
  bool use_gate;
  bool explicit_qpos;
  const char* tag;
};

bool run_correctness(const AttnCase& c, const std::vector<int32_t>& sel_idx,
                     const std::vector<int32_t>& sel_count, int sel_stride,
                     bool dense_ws = false) {
  constexpr int QD = 256;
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
  std::vector<int32_t> qpos(c.T);
  for (int i = 0; i < c.T; ++i) {
    qpos[i] = c.explicit_qpos
                  ? c.k_pos_offset + std::min(c.kv_len - c.T, 0) + i
                  : 0;
  }
  if (c.explicit_qpos) {
    // Queries are the last T positions (or the whole range when T==kv_len).
    const int base = c.k_pos_offset + std::max(0, c.kv_len - c.T);
    for (int i = 0; i < c.T; ++i) qpos[i] = base + i;
  }
  Buf dq(sess, q.size() * 2), dkv(sess, kv.size() * 2), dkpe(sess, kpe.size() * 2);
  Buf dsink(sess, sink.size() * 4), dgate(sess, gate.size() * 2);
  Buf dout_scalar(sess, qn * 2), dout_prefill(sess, qn * 2);
  Buf dqpos(sess, c.T * 4), dsel(sess, sel_idx.empty() ? 4 : sel_idx.size() * 4),
      dcnt(sess, sel_count.empty() ? 4 : sel_count.size() * 4);
  const int k_end = c.k_pos_offset + c.kv_len - 1;
  const int words = k_end >= 0 ? (k_end + 64) / 64 : 1;
  const size_t row_ws = static_cast<size_t>(c.T) * words * 8;
  const size_t union_ws =
      (c.mask_mode == 2 && !dense_ws)
          ? static_cast<size_t>((c.T + 95) / 96) * c.H * words * 8
          : 0;
  const size_t ws_bytes = row_ws + union_ws;
  Buf dws(sess, ws_bytes ? ws_bytes : 8);
  if (!dq.p || !dkv.p || !dkpe.p || !dsink.p || !dgate.p || !dout_scalar.p ||
      !dout_prefill.p || !dqpos.p || !dsel.p || !dcnt.p || !dws.p) {
    std::fprintf(stderr, "[FAIL] %s alloc\n", c.tag);
    return false;
  }
  upload(dq, q, st);
  upload(dkv, kv, st);
  upload(dkpe, kpe, st);
  upload(dsink, sink, st);
  if (c.use_gate) upload(dgate, gate, st);
  if (c.explicit_qpos) upload(dqpos, qpos, st);
  if (c.mask_mode == 2) {
    upload(dsel, sel_idx, st);
    upload(dcnt, sel_count, st);
  }

  OnecatMlaSinkAttnDesc sd{};
  sd.q = dq.p;
  sd.kv_b = dkv.p;
  sd.k_pe = dkpe.p;
  sd.sink = static_cast<const float*>(dsink.p);
  sd.gate_logits = c.use_gate ? dgate.p : nullptr;
  sd.out = dout_scalar.p;
  sd.q_positions = c.explicit_qpos ? static_cast<const int32_t*>(dqpos.p) : nullptr;
  sd.sel_idx = c.mask_mode == 2 ? static_cast<const int32_t*>(dsel.p) : nullptr;
  sd.sel_count = c.mask_mode == 2 ? static_cast<const int32_t*>(dcnt.p) : nullptr;
  sd.num_tokens = c.T;
  sd.num_heads = c.H;
  sd.kv_len = c.kv_len;
  sd.sel_stride = sel_stride;
  sd.qk_nope_dim = 192;
  sd.qk_rope_dim = 64;
  sd.v_head_dim = 256;
  sd.k_pos_offset = c.k_pos_offset;
  sd.ring_len = c.ring_len;
  sd.window = c.window;
  sd.mask_mode = c.mask_mode;
  sd.scale = 0.0625f;
  OnecatStatus sst = onecat_mla_sink_attn_fp16(&sd, st);

  OnecatMlaSinkAttnPrefillDesc pd{};
  pd.q = dq.p;
  pd.kv_b = dkv.p;
  pd.k_pe = dkpe.p;
  pd.sink = static_cast<const float*>(dsink.p);
  pd.gate_logits = c.use_gate ? dgate.p : nullptr;
  pd.out = dout_prefill.p;
  pd.q_positions = c.explicit_qpos ? static_cast<const int32_t*>(dqpos.p) : nullptr;
  pd.sel_idx = c.mask_mode == 2 ? static_cast<const int32_t*>(dsel.p) : nullptr;
  pd.sel_count = c.mask_mode == 2 ? static_cast<const int32_t*>(dcnt.p) : nullptr;
  pd.workspace = c.mask_mode == 2 ? dws.p : nullptr;
  pd.workspace_bytes = c.mask_mode == 2 ? ws_bytes : 0;
  pd.num_tokens = c.T;
  pd.num_heads = c.H;
  pd.kv_len = c.kv_len;
  pd.sel_stride = sel_stride;
  pd.qk_nope_dim = 192;
  pd.qk_rope_dim = 64;
  pd.v_head_dim = 256;
  pd.k_pos_offset = c.k_pos_offset;
  pd.ring_len = c.ring_len;
  pd.window = c.window;
  pd.mask_mode = c.mask_mode;
  pd.scale = 0.0625f;
  OnecatStatus pst = onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st);
  if (sst != ONECAT_OK || pst != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] %s status scalar=%d prefill=%d (%s)\n", c.tag,
                 (int)sst, (int)pst, onecat_last_error());
    ++g_failures;
    return false;
  }
  std::vector<half> a, b;
  download(dout_scalar, a, qn, st);
  download(dout_prefill, b, qn, st);
  float max_abs = 0.0f, max_ref = 0.0f;
  for (size_t i = 0; i < qn; ++i) {
    const float va = __half2float(a[i]), vb = __half2float(b[i]);
    if (!std::isfinite(vb)) {
      std::fprintf(stderr, "[FAIL] %s non-finite output at %zu (%f)\n", c.tag, i,
                   vb);
      ++g_failures;
      return false;
    }
    max_abs = std::max(max_abs, std::fabs(va - vb));
    max_ref = std::max(max_ref, std::fabs(va));
  }
  const bool ok = max_abs <= 6e-3f + 6e-3f * max_ref;
  std::printf("[%s] %-18s T=%d H=%d kv=%d win=%d ring=%d mode=%d gate=%d "
              "max_abs=%.5f (ref max %.3f)\n",
              ok ? "PASS" : "FAIL", c.tag, c.T, c.H, c.kv_len, c.window,
              c.ring_len, c.mask_mode, (int)c.use_gate, max_abs, max_ref);
  if (!ok) ++g_failures;
  return ok;
}

bool run_perf(const char* tag, int T, int H, int kv_len, int window,
              int mask_mode, bool use_gate, bool sparse_full, int iters) {
  SessGuard guard;
  if (onecat_session_create(0, &guard.s) != ONECAT_OK) return false;
  OnecatSession sess = guard.s;
  OnecatStream st = onecat_session_compute_stream(sess);
  constexpr int QD = 256;
  const size_t qn = static_cast<size_t>(T) * H * QD;
  auto q = rand_half(qn, -0.5f, 0.5f);
  auto kv = rand_half(static_cast<size_t>(kv_len) * H * 448, -0.5f, 0.5f);
  auto kpe = rand_half(static_cast<size_t>(kv_len) * 64, -0.5f, 0.5f);
  std::vector<float> sink(H, 0.1f);
  auto gate = rand_half(qn, -1.0f, 1.0f);
  std::vector<int32_t> sel_idx, sel_count;
  int sel_stride = 0;
  size_t ws_bytes = 0;
  const int k_end = kv_len - 1;
  const int words = k_end >= 0 ? (k_end + 64) / 64 : 1;
  if (mask_mode == 2) {
    sel_stride = 2048;
    sel_idx.assign(static_cast<size_t>(T) * sel_stride, -1);
    sel_count.resize(T);
    for (int r = 0; r < T; ++r) {
      // Sorted unique selection: own tail (last up to 4 tokens) + earliest
      // 2044 causal tokens (or all causal when r < 2048).
      std::vector<int32_t> row;
      row.reserve(2048);
      if (r < 2048) {
        for (int p = 0; p <= r; ++p) row.push_back(p);
      } else {
        for (int p = 0; p < 2044; ++p) row.push_back(p);
        for (int p = std::max(0, r - 3); p <= r; ++p) row.push_back(p);
      }
      sel_count[r] = static_cast<int32_t>(row.size());
      for (size_t i = 0; i < row.size(); ++i)
        sel_idx[static_cast<size_t>(r) * sel_stride + i] = row[i];
    }
    ws_bytes = static_cast<size_t>(T) * words * 8 +
               static_cast<size_t>((T + 95) / 96) * H * words * 8;
  }
  Buf dq(sess, q.size() * 2), dkv(sess, kv.size() * 2), dkpe(sess, kpe.size() * 2);
  Buf dsink(sess, sink.size() * 4), dgate(sess, gate.size() * 2);
  Buf dout(sess, qn * 2), dsel(sess, sel_idx.empty() ? 4 : sel_idx.size() * 4),
      dcnt(sess, sel_count.empty() ? 4 : sel_count.size() * 4);
  Buf dws(sess, ws_bytes ? ws_bytes : 4);
  if (!dq.p || !dkv.p || !dkpe.p || !dsink.p || !dgate.p || !dout.p ||
      !dsel.p || !dcnt.p || !dws.p) {
    return false;
  }
  upload(dq, q, st);
  upload(dkv, kv, st);
  upload(dkpe, kpe, st);
  upload(dsink, sink, st);
  upload(dgate, gate, st);
  if (mask_mode == 2) {
    upload(dsel, sel_idx, st);
    upload(dcnt, sel_count, st);
  }
  OnecatMlaSinkAttnPrefillDesc pd{};
  pd.q = dq.p;
  pd.kv_b = dkv.p;
  pd.k_pe = dkpe.p;
  pd.sink = static_cast<const float*>(dsink.p);
  pd.gate_logits = use_gate ? dgate.p : nullptr;
  pd.out = dout.p;
  pd.sel_idx = mask_mode == 2 ? static_cast<const int32_t*>(dsel.p) : nullptr;
  pd.sel_count = mask_mode == 2 ? static_cast<const int32_t*>(dcnt.p) : nullptr;
  pd.workspace = mask_mode == 2 ? dws.p : nullptr;
  pd.workspace_bytes = ws_bytes;
  pd.num_tokens = T;
  pd.num_heads = H;
  pd.kv_len = kv_len;
  pd.sel_stride = sel_stride;
  pd.qk_nope_dim = 192;
  pd.qk_rope_dim = 64;
  pd.v_head_dim = 256;
  pd.k_pos_offset = 0;
  pd.ring_len = 0;
  pd.window = window;
  pd.mask_mode = mask_mode;
  pd.scale = 0.0625f;
  onecat_stream_sync(st);
  OnecatStatus stt = onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st);
  onecat_stream_sync(st);
  if (stt != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] perf %s launch: %s\n", tag, onecat_last_error());
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st);
    onecat_stream_sync(st);
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count() /
                    iters;
  // Scalar baseline timing for comparison.
  OnecatMlaSinkAttnDesc sd{};
  sd.q = dq.p;
  sd.kv_b = dkv.p;
  sd.k_pe = dkpe.p;
  sd.sink = static_cast<const float*>(dsink.p);
  sd.gate_logits = use_gate ? dgate.p : nullptr;
  sd.out = dout.p;
  sd.sel_idx = mask_mode == 2 ? static_cast<const int32_t*>(dsel.p) : nullptr;
  sd.sel_count = mask_mode == 2 ? static_cast<const int32_t*>(dcnt.p) : nullptr;
  sd.num_tokens = T;
  sd.num_heads = H;
  sd.kv_len = kv_len;
  sd.sel_stride = sel_stride;
  sd.qk_nope_dim = 192;
  sd.qk_rope_dim = 64;
  sd.v_head_dim = 256;
  sd.k_pos_offset = 0;
  sd.ring_len = 0;
  sd.window = window;
  sd.mask_mode = mask_mode;
  sd.scale = 0.0625f;
  onecat_stream_sync(st);
  const int scalar_iters = 2;
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < scalar_iters; ++i) {
    onecat_mla_sink_attn_fp16(&sd, st);
    onecat_stream_sync(st);
  }
  const double s_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t1)
                          .count() /
                      scalar_iters;
  std::printf("[PERF] %-22s T=%d H=%d win=%d mode=%d gate=%d: prefill %.3f ms "
              "(scalar %.3f ms, speedup %.1fx)\n",
              tag, T, H, window, mask_mode, (int)use_gate, ms, s_ms,
              s_ms / ms);
  (void)sparse_full;
  return true;
}

}  // namespace


// ---------------------------------------------------------------------------
// Segmented DSA prefill + online-softmax combine coverage:
// compares single-call fast prefill against a 4-segment split (one zero-length
// middle segment, rows selecting only one segment / nothing, sink injected once
// on the first segment), with and without the gate epilogue, plus the compact
// union-bitset workspace path and a mask_mode 0 causal split.
// ---------------------------------------------------------------------------
bool run_segmented_checks() {
  constexpr int QD = 256;
  constexpr int T = 192;
  constexpr int H = 8;
  constexpr int kvd = 384;
  constexpr int sel_stride = 128;
  SessGuard guard;
  if (onecat_session_create(0, &guard.s) != ONECAT_OK) return false;
  OnecatSession sess = guard.s;
  OnecatStream st = onecat_session_compute_stream(sess);

  const size_t qn = static_cast<size_t>(T) * H * QD;
  auto q = rand_half(qn, -0.5f, 0.5f);
  auto kv = rand_half(static_cast<size_t>(kvd) * H * 448, -0.5f, 0.5f);
  auto kpe = rand_half(static_cast<size_t>(kvd) * 64, -0.5f, 0.5f);
  std::vector<float> sink(H);
  for (auto& v : sink) v = randf(-1.0f, 1.0f);
  auto gate = rand_half(qn, -1.0f, 1.0f);

  // Sparse selection lists covering all segments + explicit empty / one-segment rows.
  std::vector<int32_t> sel_idx(static_cast<size_t>(T) * sel_stride, -1);
  std::vector<int32_t> sel_count(T, 0);
  std::mt19937 rng(20260126);
  auto set_row = [&](int r, std::vector<int32_t> keys) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    if (keys.size() > static_cast<size_t>(sel_stride)) keys.resize(sel_stride);
    sel_count[r] = static_cast<int32_t>(keys.size());
    for (size_t i = 0; i < keys.size(); ++i)
      sel_idx[static_cast<size_t>(r) * sel_stride + i] = keys[i];
  };
  {
    std::vector<int32_t> keys;
    // row 0: no selections at all (sink-only query)
    set_row(0, keys);
    // rows 1..15: only the last segment [256,384)
    for (int r = 1; r <= 15; ++r) {
      keys.clear();
      for (int i = 0; i < 20; ++i) keys.push_back(256 + ((i * 7 + r) % 128));
      set_row(r, keys);
    }
    // rows 16..31: only the first segment [0,128)
    for (int r = 16; r <= 31; ++r) {
      keys.clear();
      for (int i = 0; i < 20; ++i) keys.push_back((i * 5 + r) % 128);
      set_row(r, keys);
    }
    // rows 32..47: only the middle segment [128,256)
    for (int r = 32; r <= 47; ++r) {
      keys.clear();
      for (int i = 0; i < 20; ++i) keys.push_back(128 + ((i * 11 + r) % 128));
      set_row(r, keys);
    }
    // remaining rows: correlated small sets spread across all segments (keeps the
    // per-CTA union compact enough to exercise the union-bitset path).
    for (int r = 48; r < T; ++r) {
      keys.clear();
      const int base_n = 12 + (r % 7);
      for (int i = 0; i < base_n; ++i) keys.push_back((i * 31 + (r % 17)) % kvd);
      // every row also includes selection entries overlapping the last segment
      for (int i = 0; i < 4; ++i) keys.push_back(256 + ((r * 3 + i * 29) % 128));
      set_row(r, keys);
    }
  }

  std::vector<int32_t> qpos(T);
  for (int r = 0; r < T; ++r) qpos[r] = kvd - 1;  // allow all selected keys

  // Reference single-call prefill (mask_mode 2), with and without gate.
  const int words_full = (kvd + 63) / 64;
  const int qblocks = (T + 95) / 96;
  const size_t ws_row = static_cast<size_t>(T) * words_full * 8;
  const size_t ws_all = ws_row + static_cast<size_t>(qblocks) * H * words_full * 8;
  // Segment slices are uploaded into a separate contiguous key buffer.
  constexpr int max_seg = 128;
  Buf dq(sess, qn * 2), dkv(sess, static_cast<size_t>(max_seg) * H * 448 * 2),
      dkpe(sess, static_cast<size_t>(max_seg) * 64 * 2),
      dsink(sess, H * 4), dgate(sess, qn * 2),
      dqpos(sess, T * 4), dsel(sess, static_cast<size_t>(T) * sel_stride * 4),
      dcnt(sess, T * 4), dws(sess, ws_all);
  Buf dout_ref(sess, qn * 2), dout_ref_ng(sess, qn * 2), dout_seg(sess, qn * 2),
      dseg_o(sess, qn * 4), dseg_ml(sess, T * H * 2 * 4),
      dacc_o(sess, qn * 4), dacc_ml(sess, T * H * 2 * 4);
  if (!dq.p || !dkv.p || !dkpe.p || !dsink.p || !dgate.p || !dqpos.p ||
      !dsel.p || !dcnt.p || !dws.p || !dout_ref.p || !dout_ref_ng.p ||
      !dout_seg.p || !dseg_o.p || !dseg_ml.p || !dacc_o.p || !dacc_ml.p) {
    std::fprintf(stderr, "[FAIL] seg: allocation failed\n");
    ++g_failures;
    return false;
  }
  CHECK_TRUE(upload(dq, q, st) && upload(dsink, sink, st) &&
                 upload(dgate, gate, st) && upload(dqpos, qpos, st) &&
                 upload(dsel, sel_idx, st) && upload(dcnt, sel_count, st),
             "seg: upload common tensors");
  // Full key/value buffers for the single-call reference.
  Buf dkv_full(sess, static_cast<size_t>(kvd) * H * 448 * 2);
  Buf dkpe_full(sess, static_cast<size_t>(kvd) * 64 * 2);
  CHECK_TRUE(dkv_full.p && dkpe_full.p && upload(dkv_full, kv, st) &&
                 upload(dkpe_full, kpe, st),
             "seg: upload full kv");
  const float scale = 1.0f / std::sqrt(static_cast<float>(QD));
  auto make_ref = [&](void* out, const void* gate_ptr) {
    OnecatMlaSinkAttnPrefillDesc pd{};
    pd.q = dq.p;
    pd.kv_b = dkv_full.p;
    pd.k_pe = dkpe_full.p;
    pd.sink = static_cast<const float*>(dsink.p);
    pd.gate_logits = gate_ptr;
    pd.out = out;
    pd.q_positions = static_cast<const int32_t*>(dqpos.p);
    pd.sel_idx = static_cast<const int32_t*>(dsel.p);
    pd.sel_count = static_cast<const int32_t*>(dcnt.p);
    pd.workspace = dws.p;
    pd.workspace_bytes = ws_all;
    pd.num_tokens = T;
    pd.num_heads = H;
    pd.kv_len = kvd;
    pd.sel_stride = sel_stride;
    pd.qk_nope_dim = 192;
    pd.qk_rope_dim = 64;
    pd.v_head_dim = 256;
    pd.k_pos_offset = 0;
    pd.ring_len = 0;
    pd.window = 0;
    pd.mask_mode = 2;
    pd.scale = scale;
    return onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st) == ONECAT_OK;
  };
  CHECK_TRUE(make_ref(dout_ref.p, dgate.p), "seg: reference gated");
  CHECK_TRUE(make_ref(dout_ref_ng.p, nullptr), "seg: reference ungated");

  const int seg_starts[4] = {0, 128, 128, 256};
  const int seg_lens[4] = {128, 0, 128, 128};
  auto run_segmented = [&](void* out, const void* gate_ptr, bool full_ws) {
    for (int si = 0; si < 4; ++si) {
      const int ss = seg_starts[si];
      const int sl = seg_lens[si];
      if (sl > 0) {
        std::vector<half> skv(static_cast<size_t>(sl) * H * 448);
        std::vector<half> skpe(static_cast<size_t>(sl) * 64);
        std::copy(kv.begin() + static_cast<size_t>(ss) * H * 448,
                  kv.begin() + static_cast<size_t>(ss + sl) * H * 448,
                  skv.begin());
        std::copy(kpe.begin() + static_cast<size_t>(ss) * 64,
                  kpe.begin() + static_cast<size_t>(ss + sl) * 64,
                  skpe.begin());
        CHECK_TRUE(upload(dkv, skv, st) && upload(dkpe, skpe, st),
                   "seg: upload segment kv");
      }
      const int seg_words = (ss + sl - 1 + 64) / 64;
      const size_t row_bytes =
          static_cast<size_t>(T) * static_cast<size_t>(seg_words) * 8;
      OnecatHy41MlaPrefillSegDesc sd{};
      sd.q = dq.p;
      sd.kv_b = sl > 0 ? dkv.p : nullptr;
      sd.k_pe = sl > 0 ? dkpe.p : nullptr;
      sd.sink = static_cast<const float*>(dsink.p);
      sd.gate_logits = nullptr;
      sd.out = dseg_o.p;
      sd.q_positions = static_cast<const int32_t*>(dqpos.p);
      sd.sel_idx = static_cast<const int32_t*>(dsel.p);
      sd.sel_count = static_cast<const int32_t*>(dcnt.p);
      sd.workspace = dws.p;
      sd.workspace_bytes = full_ws ? ws_all : row_bytes;
      sd.num_tokens = T;
      sd.num_heads = H;
      sd.kv_len = sl;
      sd.sel_stride = sel_stride;
      sd.qk_nope_dim = 192;
      sd.qk_rope_dim = 64;
      sd.v_head_dim = 256;
      sd.k_pos_offset = ss;
      sd.ring_len = 0;
      sd.window = 0;
      sd.mask_mode = 2;
      sd.scale = scale;
      sd.seg_ml = static_cast<float*>(dseg_ml.p);
      sd.inject_sink = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_seg_fp16(&sd, st) ==
                     ONECAT_OK,
                 "seg: segmented prefill segment");
      OnecatHy41AttnSegAccumDesc ad{};
      ad.acc_o = static_cast<float*>(dacc_o.p);
      ad.acc_ml = static_cast<float*>(dacc_ml.p);
      ad.seg_o = static_cast<const float*>(dseg_o.p);
      ad.seg_ml = static_cast<const float*>(dseg_ml.p);
      ad.rows = T;
      ad.heads = H;
      ad.dim = QD;
      ad.reset = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_attn_seg_accumulate_fp32(&ad, st) == ONECAT_OK,
                 "seg: accumulate");
    }
    OnecatHy41AttnSegFinalizeDesc fd{};
    fd.acc_o = static_cast<const float*>(dacc_o.p);
    fd.acc_ml = static_cast<const float*>(dacc_ml.p);
    fd.gate_logits = static_cast<const uint16_t*>(gate_ptr);
    fd.out = static_cast<uint16_t*>(out);
    fd.rows = T;
    fd.heads = H;
    fd.dim = QD;
    return onecat_hy41_attn_seg_finalize_fp16(&fd, st) == ONECAT_OK;
  };

  float worst = 0.0f;
  auto compare = [&](Buf& a, Buf& b, const char* tag) -> float {
    CHECK_TRUE(upload(dseg_o, std::vector<float>(qn, 0.0f), st),
               "seg: zero scratch upload");
    (void)a;
    (void)b;
    std::vector<half> va, vb;
    CHECK_TRUE(download(a, va, qn, st) && download(b, vb, qn, st),
               "seg: download compare");
    float mx = 0.0f;
    for (size_t i = 0; i < qn; ++i) {
      const float d = std::fabs(__half2float(va[i]) - __half2float(vb[i]));
      if (d > mx) mx = d;
    }
    worst = std::max(worst, mx);
    std::printf("[SEG] %-24s max_abs=%.6f\n", tag, mx);
    return mx;
  };

  CHECK_TRUE(run_segmented(dout_seg.p, dgate.p, true), "seg: run gated union-ws");
  const float mx_g = compare(dout_seg, dout_ref, "sparse-gated-unionws");
  CHECK_TRUE(mx_g <= 5e-4f, "seg: sparse gated max_abs tolerance");

  CHECK_TRUE(run_segmented(dout_seg.p, nullptr, true),
             "seg: run ungated union-ws");
  const float mx_ng = compare(dout_seg, dout_ref_ng, "sparse-ungated-unionws");
  CHECK_TRUE(mx_ng <= 5e-4f, "seg: sparse ungated max_abs tolerance");

  CHECK_TRUE(run_segmented(dout_seg.p, dgate.p, false),
             "seg: run gated dense-bitset");
  const float mx_d = compare(dout_seg, dout_ref, "sparse-gated-densews");
  CHECK_TRUE(mx_d <= 5e-4f, "seg: sparse dense-ws max_abs tolerance");

  // mask_mode 0 causal split: queries at absolute positions 192..383 over keys 0..383.
  {
    std::vector<int32_t> qpos_c(T);
    for (int r = 0; r < T; ++r) qpos_c[r] = 192 + r;
    CHECK_TRUE(upload(dqpos, qpos_c, st), "seg: upload causal qpos");
    auto run_ref_causal = [&](void* out, const void* gate_ptr) {
      OnecatMlaSinkAttnPrefillDesc pd{};
      pd.q = dq.p;
      pd.kv_b = dkv_full.p;
      pd.k_pe = dkpe_full.p;
      pd.sink = static_cast<const float*>(dsink.p);
      pd.gate_logits = gate_ptr;
      pd.out = out;
      pd.q_positions = static_cast<const int32_t*>(dqpos.p);
      pd.workspace = nullptr;
      pd.workspace_bytes = 0;
      pd.num_tokens = T;
      pd.num_heads = H;
      pd.kv_len = kvd;
      pd.sel_stride = 0;
      pd.qk_nope_dim = 192;
      pd.qk_rope_dim = 64;
      pd.v_head_dim = 256;
      pd.k_pos_offset = 0;
      pd.ring_len = 0;
      pd.window = 0;
      pd.mask_mode = 0;
      pd.scale = scale;
      return onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st) == ONECAT_OK;
    };
    CHECK_TRUE(run_ref_causal(dout_ref.p, dgate.p), "seg: causal reference");
    for (int si = 0; si < 4; ++si) {
      const int ss = seg_starts[si];
      const int sl = seg_lens[si];
      if (sl > 0) {
        std::vector<half> skv(static_cast<size_t>(sl) * H * 448);
        std::vector<half> skpe(static_cast<size_t>(sl) * 64);
        std::copy(kv.begin() + static_cast<size_t>(ss) * H * 448,
                  kv.begin() + static_cast<size_t>(ss + sl) * H * 448,
                  skv.begin());
        std::copy(kpe.begin() + static_cast<size_t>(ss) * 64,
                  kpe.begin() + static_cast<size_t>(ss + sl) * 64,
                  skpe.begin());
        CHECK_TRUE(upload(dkv, skv, st) && upload(dkpe, skpe, st),
                   "seg: causal upload segment kv");
      }
      OnecatHy41MlaPrefillSegDesc sd{};
      sd.q = dq.p;
      sd.kv_b = sl > 0 ? dkv.p : nullptr;
      sd.k_pe = sl > 0 ? dkpe.p : nullptr;
      sd.sink = static_cast<const float*>(dsink.p);
      sd.out = dseg_o.p;
      sd.q_positions = static_cast<const int32_t*>(dqpos.p);
      sd.workspace = nullptr;
      sd.workspace_bytes = 0;
      sd.num_tokens = T;
      sd.num_heads = H;
      sd.kv_len = sl;
      sd.sel_stride = 0;
      sd.qk_nope_dim = 192;
      sd.qk_rope_dim = 64;
      sd.v_head_dim = 256;
      sd.k_pos_offset = ss;
      sd.ring_len = 0;
      sd.window = 0;
      sd.mask_mode = 0;
      sd.scale = scale;
      sd.seg_ml = static_cast<float*>(dseg_ml.p);
      sd.inject_sink = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_seg_fp16(&sd, st) ==
                     ONECAT_OK,
                 "seg: causal segment");
      OnecatHy41AttnSegAccumDesc ad{};
      ad.acc_o = static_cast<float*>(dacc_o.p);
      ad.acc_ml = static_cast<float*>(dacc_ml.p);
      ad.seg_o = static_cast<const float*>(dseg_o.p);
      ad.seg_ml = static_cast<const float*>(dseg_ml.p);
      ad.rows = T;
      ad.heads = H;
      ad.dim = QD;
      ad.reset = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_attn_seg_accumulate_fp32(&ad, st) == ONECAT_OK,
                 "seg: causal accumulate");
    }
    OnecatHy41AttnSegFinalizeDesc fd{};
    fd.acc_o = static_cast<const float*>(dacc_o.p);
    fd.acc_ml = static_cast<const float*>(dacc_ml.p);
    fd.gate_logits = static_cast<const uint16_t*>(dgate.p);
    fd.out = static_cast<uint16_t*>(dout_seg.p);
    fd.rows = T;
    fd.heads = H;
    fd.dim = QD;
    CHECK_TRUE(onecat_hy41_attn_seg_finalize_fp16(&fd, st) == ONECAT_OK,
               "seg: causal finalize");
    const float mx_c = compare(dout_seg, dout_ref, "causal-gated");
    CHECK_TRUE(mx_c <= 5e-4f, "seg: causal max_abs tolerance");
  }

  // -------------------------------------------------------------------------
  // Short query chunk (T=32 < 96): scalar prefill kernel segmented path.
  // Segments [0,24), [24,0) empty, [24,24), [48,48): the first range (<32)
  // exercises the scalar kernel's compact small-range branch, the last (48)
  // its full-width WMMA branch.
  // -------------------------------------------------------------------------
  {
    constexpr int T2 = 32, H2 = 8, K2 = 96, S2 = 64;
    const size_t qn2 = static_cast<size_t>(T2) * H2 * QD;
    auto q2 = rand_half(qn2, -0.5f, 0.5f);
    auto kv2 = rand_half(static_cast<size_t>(K2) * H2 * 448, -0.5f, 0.5f);
    auto kpe2 = rand_half(static_cast<size_t>(K2) * 64, -0.5f, 0.5f);
    std::vector<float> sink2(H2);
    for (auto& v : sink2) v = randf(-1.0f, 1.0f);
    auto gate2 = rand_half(qn2, -1.0f, 1.0f);
    std::vector<int32_t> sel2(static_cast<size_t>(T2) * S2, -1);
    std::vector<int32_t> cnt2(T2, 0);
    auto set_row2 = [&](int r, std::vector<int32_t> keys) {
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
      if (keys.size() > static_cast<size_t>(S2)) keys.resize(S2);
      cnt2[r] = static_cast<int32_t>(keys.size());
      for (size_t i = 0; i < keys.size(); ++i)
        sel2[static_cast<size_t>(r) * S2 + i] = keys[i];
    };
    for (int r = 0; r < T2; ++r) {
      std::vector<int32_t> keys;
      if (r == 0) {
        // no selections (sink-only query)
      } else if (r < 8) {
        for (int i = 0; i < 6; ++i) keys.push_back(48 + ((i * 7 + r) % 48));
      } else if (r < 16) {
        for (int i = 0; i < 6; ++i) keys.push_back((i * 5 + r) % 24);
      } else if (r < 24) {
        for (int i = 0; i < 6; ++i) keys.push_back(24 + ((i * 9 + r) % 24));
      } else {
        for (int i = 0; i < 10; ++i) keys.push_back((i * 13 + r * 3) % K2);
      }
      set_row2(r, keys);
    }
    std::vector<int32_t> qpos2(T2, K2 - 1);
    Buf bq(sess, qn2 * 2), bkv(sess, static_cast<size_t>(K2) * H2 * 448 * 2),
        bkpe(sess, static_cast<size_t>(K2) * 64 * 2), bsink(sess, H2 * 4),
        bgate(sess, qn2 * 2), bqpos(sess, T2 * 4),
        bsel(sess, static_cast<size_t>(T2) * S2 * 4), bcnt(sess, T2 * 4),
        bws(sess, static_cast<size_t>(T2) * 4 * 8),
        bref(sess, qn2 * 2), bseg(sess, qn2 * 2), bsego(sess, qn2 * 4),
        bsegml(sess, T2 * H2 * 2 * 4), bacco(sess, qn2 * 4),
        baccml(sess, T2 * H2 * 2 * 4);
    CHECK_TRUE(bq.p && bkv.p && bkpe.p && bsink.p && bgate.p && bqpos.p &&
                   bsel.p && bcnt.p && bws.p && bref.p && bseg.p && bsego.p &&
                   bsegml.p && bacco.p && baccml.p,
               "seg-short: alloc");
    CHECK_TRUE(upload(bq, q2, st) && upload(bkv, kv2, st) &&
                   upload(bkpe, kpe2, st) && upload(bsink, sink2, st) &&
                   upload(bgate, gate2, st) && upload(bqpos, qpos2, st) &&
                   upload(bsel, sel2, st) && upload(bcnt, cnt2, st),
               "seg-short: upload");
    OnecatMlaSinkAttnPrefillDesc pd{};
    pd.q = bq.p;
    pd.kv_b = bkv.p;
    pd.k_pe = bkpe.p;
    pd.sink = static_cast<const float*>(bsink.p);
    pd.gate_logits = bgate.p;
    pd.out = bref.p;
    pd.q_positions = static_cast<const int32_t*>(bqpos.p);
    pd.sel_idx = static_cast<const int32_t*>(bsel.p);
    pd.sel_count = static_cast<const int32_t*>(bcnt.p);
    pd.workspace = bws.p;
    pd.workspace_bytes = static_cast<size_t>(T2) * 4 * 8;
    pd.num_tokens = T2;
    pd.num_heads = H2;
    pd.kv_len = K2;
    pd.sel_stride = S2;
    pd.qk_nope_dim = 192;
    pd.qk_rope_dim = 64;
    pd.v_head_dim = 256;
    pd.k_pos_offset = 0;
    pd.ring_len = 0;
    pd.window = 0;
    pd.mask_mode = 2;
    pd.scale = scale;
    CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st) == ONECAT_OK,
               "seg-short: reference");
    const int ss2[4] = {0, 24, 24, 48};
    const int sl2[4] = {24, 0, 24, 48};
    for (int si = 0; si < 4; ++si) {
      const int ss = ss2[si];
      const int sl = sl2[si];
      if (sl > 0) {
        std::vector<half> skv(static_cast<size_t>(sl) * H2 * 448);
        std::vector<half> skpe(static_cast<size_t>(sl) * 64);
        std::copy(kv2.begin() + static_cast<size_t>(ss) * H2 * 448,
                  kv2.begin() + static_cast<size_t>(ss + sl) * H2 * 448,
                  skv.begin());
        std::copy(kpe2.begin() + static_cast<size_t>(ss) * 64,
                  kpe2.begin() + static_cast<size_t>(ss + sl) * 64,
                  skpe.begin());
        CHECK_TRUE(upload(bkv, skv, st) && upload(bkpe, skpe, st),
                   "seg-short: upload segment kv");
      }
      OnecatHy41MlaPrefillSegDesc sd{};
      sd.q = bq.p;
      sd.kv_b = sl > 0 ? bkv.p : nullptr;
      sd.k_pe = sl > 0 ? bkpe.p : nullptr;
      sd.sink = static_cast<const float*>(bsink.p);
      sd.out = bsego.p;
      sd.q_positions = static_cast<const int32_t*>(bqpos.p);
      sd.sel_idx = static_cast<const int32_t*>(bsel.p);
      sd.sel_count = static_cast<const int32_t*>(bcnt.p);
      sd.workspace = bws.p;
      sd.workspace_bytes = static_cast<size_t>(T2) * 4 * 8;
      sd.num_tokens = T2;
      sd.num_heads = H2;
      sd.kv_len = sl;
      sd.sel_stride = S2;
      sd.qk_nope_dim = 192;
      sd.qk_rope_dim = 64;
      sd.v_head_dim = 256;
      sd.k_pos_offset = ss;
      sd.ring_len = 0;
      sd.window = 0;
      sd.mask_mode = 2;
      sd.scale = scale;
      sd.seg_ml = static_cast<float*>(bsegml.p);
      sd.inject_sink = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_seg_fp16(&sd, st) ==
                     ONECAT_OK,
                 "seg-short: segment");
      OnecatHy41AttnSegAccumDesc ad{};
      ad.acc_o = static_cast<float*>(bacco.p);
      ad.acc_ml = static_cast<float*>(baccml.p);
      ad.seg_o = static_cast<const float*>(bsego.p);
      ad.seg_ml = static_cast<const float*>(bsegml.p);
      ad.rows = T2;
      ad.heads = H2;
      ad.dim = QD;
      ad.reset = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_attn_seg_accumulate_fp32(&ad, st) == ONECAT_OK,
                 "seg-short: accumulate");
    }
    OnecatHy41AttnSegFinalizeDesc fd{};
    fd.acc_o = static_cast<const float*>(bacco.p);
    fd.acc_ml = static_cast<const float*>(baccml.p);
    fd.gate_logits = static_cast<const uint16_t*>(bgate.p);
    fd.out = static_cast<uint16_t*>(bseg.p);
    fd.rows = T2;
    fd.heads = H2;
    fd.dim = QD;
    CHECK_TRUE(onecat_hy41_attn_seg_finalize_fp16(&fd, st) == ONECAT_OK,
               "seg-short: finalize");
    std::vector<half> vr, vs;
    CHECK_TRUE(download(bref, vr, qn2, st) && download(bseg, vs, qn2, st),
               "seg-short: download");
    float mx2 = 0.0f;
    for (size_t i = 0; i < qn2; ++i) {
      const float d = std::fabs(__half2float(vr[i]) - __half2float(vs[i]));
      if (d > mx2) mx2 = d;
    }
    worst = std::max(worst, mx2);
    std::printf("[SEG] %-24s max_abs=%.6f\n", "short-T32-gated", mx2);
    CHECK_TRUE(mx2 <= 5e-4f, "seg-short: max_abs tolerance");
  }
  std::printf("[SEG] worst max_abs=%.6f\n", worst);
  return true;
}


// 100K-context segmented prefill benchmark: T=2048 sparse (mask2, 511 pools +
// own tail), keys 0..100031 split into 4 segments [0,32768), [32768,32768)
// empty, [65536,32768), [98304,1728); compares segmented op + combine vs the
// single-call fast kernel and checks output agreement.
bool run_seg_perf_100k() {
  constexpr int QD = 256, T = 2048, H = 8, KV = 100032, STRIDE = 2048;
  SessGuard guard;
  if (onecat_session_create(0, &guard.s) != ONECAT_OK) return false;
  OnecatSession sess = guard.s;
  OnecatStream st = onecat_session_compute_stream(sess);
  const size_t qn = static_cast<size_t>(T) * H * QD;
  auto q = rand_half(qn, -0.5f, 0.5f);
  auto kv = rand_half(static_cast<size_t>(KV) * H * 448, -0.5f, 0.5f);
  auto kpe = rand_half(static_cast<size_t>(KV) * 64, -0.5f, 0.5f);
  std::vector<float> sink(H);
  for (auto& v : sink) v = randf(-1.0f, 1.0f);
  std::vector<int32_t> qpos(T);
  for (int r = 0; r < T; ++r) qpos[r] = KV - T + r;
  std::vector<int32_t> sel(static_cast<size_t>(T) * STRIDE, -1);
  std::vector<int32_t> cnt(T, 0);
  std::vector<int32_t> row;
  row.reserve(2048);
  for (int r = 0; r < T; ++r) {
    const int pos = qpos[r];
    const int n_causal = pos / 4;
    const int g0 = (pos / 4) * 4;
    row.clear();
    for (int i = 0; i < 511; ++i) {
      const int p = static_cast<int>((static_cast<int64_t>(i) * n_causal) / 511);
      if (!row.empty() && p * 4 <= row.back()) continue;
      for (int t = 0; t < 4; ++t) row.push_back(p * 4 + t);
    }
    for (int t = g0; t <= pos; ++t) row.push_back(t);
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
    cnt[r] = static_cast<int32_t>(std::min<size_t>(row.size(), STRIDE));
    for (int i = 0; i < cnt[r]; ++i)
      sel[static_cast<size_t>(r) * STRIDE + i] = row[i];
  }
  const int words = (KV + 63) / 64;
  const int qblocks = (T + 95) / 96;
  const size_t ws_bytes = static_cast<size_t>(T) * words * 8 +
                          static_cast<size_t>(qblocks) * H * words * 8;
  Buf dq(sess, qn * 2), dkv(sess, static_cast<size_t>(KV) * H * 448 * 2),
      dkpe(sess, static_cast<size_t>(KV) * 64 * 2), dsink(sess, H * 4),
      dqpos(sess, T * 4), dsel(sess, static_cast<size_t>(T) * STRIDE * 4),
      dcnt(sess, T * 4), dws(sess, ws_bytes), dout_ref(sess, qn * 2),
      dout_seg(sess, qn * 2), dseg_o(sess, qn * 4), dseg_ml(sess, T * H * 2 * 4),
      dacc_o(sess, qn * 4), dacc_ml(sess, T * H * 2 * 4);
  if (!dq.p || !dkv.p || !dkpe.p || !dsink.p || !dqpos.p || !dsel.p ||
      !dcnt.p || !dws.p || !dout_ref.p || !dout_seg.p || !dseg_o.p ||
      !dseg_ml.p || !dacc_o.p || !dacc_ml.p) {
    std::fprintf(stderr, "[FAIL] seg-100k: alloc\n");
    ++g_failures;
    return false;
  }
  CHECK_TRUE(upload(dq, q, st) && upload(dkv, kv, st) && upload(dkpe, kpe, st) &&
                 upload(dsink, sink, st) && upload(dqpos, qpos, st) &&
                 upload(dsel, sel, st) && upload(dcnt, cnt, st),
             "seg-100k: upload");
  const float scale = 1.0f / std::sqrt(static_cast<float>(QD));
  OnecatMlaSinkAttnPrefillDesc pd{};
  pd.q = dq.p;
  pd.kv_b = dkv.p;
  pd.k_pe = dkpe.p;
  pd.sink = static_cast<const float*>(dsink.p);
  pd.out = dout_ref.p;
  pd.q_positions = static_cast<const int32_t*>(dqpos.p);
  pd.sel_idx = static_cast<const int32_t*>(dsel.p);
  pd.sel_count = static_cast<const int32_t*>(dcnt.p);
  pd.workspace = dws.p;
  pd.workspace_bytes = ws_bytes;
  pd.num_tokens = T;
  pd.num_heads = H;
  pd.kv_len = KV;
  pd.sel_stride = STRIDE;
  pd.qk_nope_dim = 192;
  pd.qk_rope_dim = 64;
  pd.v_head_dim = 256;
  pd.k_pos_offset = 0;
  pd.ring_len = 0;
  pd.window = 0;
  pd.mask_mode = 2;
  pd.scale = scale;
  CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st) == ONECAT_OK,
             "seg-100k: single-call");
  const int ss[4] = {0, 32768, 65536, 98304};
  const int sl[4] = {32768, 32768, 32768, 1728};
  auto run_seg_100k = [&](bool full_ws) {
    for (int si = 0; si < 4; ++si) {
      const int start = ss[si];
      const int len = sl[si];
      if (len == 0) continue;
      OnecatHy41MlaPrefillSegDesc sd{};
      sd.q = dq.p;
      sd.kv_b = reinterpret_cast<const void*>(
          reinterpret_cast<const uint8_t*>(dkv.p) +
          static_cast<size_t>(start) * H * 448 * 2);
      sd.k_pe = reinterpret_cast<const void*>(
          reinterpret_cast<const uint8_t*>(dkpe.p) +
          static_cast<size_t>(start) * 64 * 2);
      sd.sink = static_cast<const float*>(dsink.p);
      sd.out = dseg_o.p;
      sd.q_positions = static_cast<const int32_t*>(dqpos.p);
      sd.sel_idx = static_cast<const int32_t*>(dsel.p);
      sd.sel_count = static_cast<const int32_t*>(dcnt.p);
      sd.workspace = dws.p;
      const int seg_words = (start + len - 1 + 64) / 64;
      sd.workspace_bytes =
          full_ws ? ws_bytes
                  : static_cast<size_t>(T) * seg_words * 8;
      sd.num_tokens = T;
      sd.num_heads = H;
      sd.kv_len = len;
      sd.sel_stride = STRIDE;
      sd.qk_nope_dim = 192;
      sd.qk_rope_dim = 64;
      sd.v_head_dim = 256;
      sd.k_pos_offset = start;
      sd.ring_len = 0;
      sd.window = 0;
      sd.mask_mode = 2;
      sd.scale = scale;
      sd.seg_ml = static_cast<float*>(dseg_ml.p);
      sd.inject_sink = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_seg_fp16(&sd, st) ==
                     ONECAT_OK,
                 "seg-100k: seg");
      OnecatHy41AttnSegAccumDesc ad{};
      ad.acc_o = static_cast<float*>(dacc_o.p);
      ad.acc_ml = static_cast<float*>(dacc_ml.p);
      ad.seg_o = static_cast<const float*>(dseg_o.p);
      ad.seg_ml = static_cast<const float*>(dseg_ml.p);
      ad.rows = T;
      ad.heads = H;
      ad.dim = QD;
      ad.reset = (si == 0) ? 1 : 0;
      CHECK_TRUE(onecat_hy41_attn_seg_accumulate_fp32(&ad, st) == ONECAT_OK,
                 "seg-100k: accum");
    }
    OnecatHy41AttnSegFinalizeDesc fd{};
    fd.acc_o = static_cast<const float*>(dacc_o.p);
    fd.acc_ml = static_cast<const float*>(dacc_ml.p);
    fd.out = static_cast<uint16_t*>(dout_seg.p);
    fd.rows = T;
    fd.heads = H;
    fd.dim = QD;
    CHECK_TRUE(onecat_hy41_attn_seg_finalize_fp16(&fd, st) == ONECAT_OK,
               "seg-100k: finalize");
    return true;
  };
  auto diff_and_print = [&](const char* tag) -> float {
    std::vector<half> vr, vs;
    CHECK_TRUE(download(dout_ref, vr, qn, st) && download(dout_seg, vs, qn, st),
               "seg-100k: download");
    float mx = 0.0f;
    size_t mx_i = 0;
    std::vector<float> qbmax((T + 95) / 96, 0.0f);
    for (size_t i = 0; i < qn; ++i) {
      const float d = std::fabs(__half2float(vr[i]) - __half2float(vs[i]));
      if (d > mx) {
        mx = d;
        mx_i = i;
      }
      const int r = static_cast<int>(i / (static_cast<size_t>(H) * QD));
      const size_t qi = static_cast<size_t>(r / 96);
      if (i < qn && d > qbmax[qi]) qbmax[qi] = d;
    }
    const int mrow = static_cast<int>(mx_i / (static_cast<size_t>(H) * QD));
    const int mhead = static_cast<int>((mx_i / QD) % H);
    const int mdim = static_cast<int>(mx_i % QD);
    int badqbs = 0;
    for (size_t q = 0; q < qbmax.size(); ++q)
      if (qbmax[q] > 5e-4f) ++badqbs;
    std::printf("[SEG-100K] %-22s max_abs=%.6f at row=%d head=%d dim=%d; bad_qblocks=%d/%zu\n",
                tag, mx, mrow, mhead, mdim, badqbs, qbmax.size());
    for (size_t q = 0; q < qbmax.size() && badqbs > 0 && q < 2; ++q) {
      if (qbmax[q] > 5e-4f)
        std::printf("[SEG-100K]   qblock %zu rows [%zu,%zu) max=%.6f\n", q,
                    q * 96, std::min(T, static_cast<int>((q + 1) * 96)),
                    qbmax[q]);
    }
    return mx;
  };
  CHECK_TRUE(run_seg_100k(true), "seg-100k: run union");
  const float mx = diff_and_print("seg-union vs ref-union");
  // Dense-bitset segmented variant (no union workspace) vs union reference.
  CHECK_TRUE(run_seg_100k(false), "seg-100k: run dense");
  (void)diff_and_print("seg-dense vs ref-union");
  // Single-call reference with dense (non-union) workspace vs union reference.
  pd.workspace_bytes = static_cast<size_t>(T) * words * 8;
  CHECK_TRUE(onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st) == ONECAT_OK,
             "seg-100k: single-call dense");
  std::swap(dout_ref.p, dout_seg.p);
  CHECK_TRUE(run_seg_100k(true), "seg-100k: run union2");
  (void)diff_and_print("single-dense vs ref-union");
  std::swap(dout_ref.p, dout_seg.p);
  pd.workspace_bytes = ws_bytes;  // restore union reference config for timing
  auto time_ms = [&](auto&& fn, int iters) {
    onecat_stream_sync(st);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      fn();
      onecat_stream_sync(st);
    }
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count() /
           iters;
  };
  const double single_ms = time_ms(
      [&]() { onecat_hy41_mla_sink_attn_prefill_fp16(&pd, st); }, 2);
  const double seg_ms = time_ms([&]() { run_seg_100k(true); }, 2);
  std::printf("[PERF-100K] T=2048 H=8 kv=100032 sparse511: single=%.2f ms "
              "segmented(4 seg: 32k+32k+32k+1.7k)=%.2f ms max_abs=%.6f\n",
              single_ms, seg_ms, mx);
  CHECK_TRUE(mx <= 5e-4f, "seg-100k: max_abs tolerance");
  return true;
}

int main() {
  bool ok = true;
  {
    AttnCase c{130, 8, 130, 0, 0, 0, 0, true, false, "causal-gate"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    AttnCase c{130, 8, 130, 0, 0, 0, 0, true, true, "causal-qpos"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    AttnCase c{160, 16, 160, 0, 0, 64, 0, true, true, "swa-window64"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    // Keys are absolute [50, 169]; queries absolute [50, 169]; window 64.
    AttnCase c{120, 8, 120, 50, 0, 64, 0, false, true, "swa-koff50"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    AttnCase c{1, 8, 1, 0, 0, 0, 0, true, true, "T1"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    // Sparse selection lists: random subsets incl. empty rows.
    const int T = 130, H = 8, stride = 64;
    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * stride, -1);
    std::vector<int32_t> sel_count(T);
    std::mt19937 rng(99);
    for (int r = 0; r < T; ++r) {
      std::vector<int32_t> pool;
      for (int p = 0; p <= r; ++p) pool.push_back(p);
      std::shuffle(pool.begin(), pool.end(), rng);
      int cnt = (r % 17 == 0) ? 0 : std::min<int>(static_cast<int>(pool.size()),
                                                  r % 40 + 1);
      std::sort(pool.begin(), pool.begin() + cnt);
      sel_count[r] = cnt;
      for (int i = 0; i < cnt; ++i)
        sel_idx[static_cast<size_t>(r) * stride + i] = pool[i];
    }
    AttnCase c{T, H, T, 0, 0, 0, 2, true, true, "sparse-list"};
    ok = run_correctness(c, sel_idx, sel_count, stride) && ok;
    AttnCase cd{T, H, T, 0, 0, 0, 2, true, true, "sparse-list-dws"};
    ok = run_correctness(cd, sel_idx, sel_count, stride, true) && ok;
  }
  {
    AttnCase c{257, 8, 257, 0, 0, 0, 0, true, false, "causal-257-tail"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    // Long-context sparse selection lists (T=2049 > 2048): 511 pools * 4 +
    // own tail (or all causal for rows < 2048), compared against scalar.
    const int T = 2049, H = 8, stride = 2048;
    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * stride, -1);
    std::vector<int32_t> sel_count(T);
    for (int r = 0; r < T; ++r) {
      std::vector<int32_t> row;
      row.reserve(2048);
      if (r < 2048) {
        for (int p = 0; p <= r; ++p) row.push_back(p);
      } else {
        for (int p = 0; p < 2044; ++p) row.push_back(p);
        const int g0 = (r / 4) * 4;
        for (int p = g0; p <= r; ++p) row.push_back(p);
      }
      sel_count[r] = static_cast<int32_t>(row.size());
      for (size_t i = 0; i < row.size(); ++i)
        sel_idx[static_cast<size_t>(r) * stride + i] = row[i];
    }
    AttnCase c{T, H, T, 0, 0, 0, 2, true, true, "sparse-2049"};
    ok = run_correctness(c, sel_idx, sel_count, stride) && ok;
    AttnCase cd{T, H, T, 0, 0, 0, 2, true, true, "sparse-2049-densews"};
    ok = run_correctness(cd, sel_idx, sel_count, stride, true) && ok;
  }
  // ---- fast 12-warp raw-mma prefill kernel coverage (T >= 96) ----
  {
    AttnCase c{300, 8, 300, 0, 0, 0, 0, true, false, "fast-causal-300"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    AttnCase c{300, 8, 300, 0, 0, 0, 0, false, false, "fast-causal-300-nogate"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    AttnCase c{300, 16, 300, 0, 0, 64, 0, true, true, "fast-swa-300-win64"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    AttnCase c{300, 8, 300, 100, 0, 0, 0, true, true, "fast-koff100-300"};
    ok = run_correctness(c, {}, {}, 0) && ok;
  }
  {
    // Realistic causal dense sparse rows: every causal token selected (all
    // causal pools + own tail), stride 512; exercises new kernel bitset path.
    const int T = 300, H = 8, stride = 512;
    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * stride, -1);
    std::vector<int32_t> sel_count(T);
    for (int r = 0; r < T; ++r) {
      sel_count[r] = r + 1;
      for (int p = 0; p <= r; ++p)
        sel_idx[static_cast<size_t>(r) * stride + p] = p;
    }
    AttnCase c{T, H, T, 0, 0, 0, 2, true, false, "fast-sparse-300"};
    ok = run_correctness(c, sel_idx, sel_count, stride) && ok;
    AttnCase cd{T, H, T, 0, 0, 0, 2, true, false, "fast-sparse-300-dws"};
    ok = run_correctness(cd, sel_idx, sel_count, stride, true) && ok;
  }
  {
    // Correlated sparse rows (all queries select the same 16 early tokens):
    // per-CTA union is 16 << range, forcing the compact union path vs scalar.
    const int T = 300, H = 8, stride = 64;
    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * stride, -1);
    std::vector<int32_t> sel_count(T);
    for (int r = 0; r < T; ++r) {
      const int cnt = std::min(16, r + 1);  // causal: entries <= qpos=r
      sel_count[r] = cnt;
      for (int p = 0; p < cnt; ++p)
        sel_idx[static_cast<size_t>(r) * stride + p] = p;
    }
    AttnCase c{T, H, T, 0, 0, 0, 2, true, false, "fast-sparse-union300"};
    ok = run_correctness(c, sel_idx, sel_count, stride) && ok;
  }
  {
    // Long-context chunk (T=2048, kv=16384, mode2): every query selects 511
    // pools spread over its causal history + own tail (count 2048); exercises
    // the fast kernel's full 16K key scan and bitset masking vs scalar.
    const int T = 2048, H = 8, kv = 16384, stride = 2048;
    std::vector<int32_t> sel_idx(static_cast<size_t>(T) * stride, -1);
    std::vector<int32_t> sel_count(T, 0);
    for (int r = 0; r < T; ++r) {
      const int pos = kv - T + r;
      const int n_causal = pos / 4;
      const int g0 = (pos / 4) * 4;
      std::vector<int32_t> row;
      row.reserve(2048);
      for (int i = 0; i < 511; ++i) {
        const int p = static_cast<int>((static_cast<int64_t>(i) * n_causal) / 511);
        if (!row.empty() && p * 4 <= row.back()) continue;
        for (int t = 0; t < 4; ++t) row.push_back(p * 4 + t);
      }
      for (int t = g0; t <= pos; ++t) row.push_back(t);
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end()), row.end());
      sel_count[r] = static_cast<int32_t>(std::min<size_t>(row.size(), stride));
      for (int i = 0; i < sel_count[r]; ++i)
        sel_idx[static_cast<size_t>(r) * stride + i] = row[i];
    }
    AttnCase c{T, H, kv, 0, 0, 0, 2, true, false, "fast-sparse-kv16384"};
    ok = run_correctness(c, sel_idx, sel_count, stride) && ok;
  }
  ok = run_segmented_checks() && ok;
  ok = run_seg_perf_100k() && ok;
  if (ok) {
    run_perf("llama-dsa-causal", 2048, 8, 2048, 0, 0, true, false, 5);
    run_perf("swa-window512", 2048, 16, 2048, 512, 0, true, false, 5);
    run_perf("sparse-4096", 4096, 8, 4096, 0, 2, true, true, 3);
  }
  if (!ok || g_failures != 0) {
    std::printf("test_hy41_attn_prefill: FAIL (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("test_hy41_attn_prefill: PASS\n");
  return 0;
}
