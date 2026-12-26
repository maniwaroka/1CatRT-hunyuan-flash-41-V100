// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Hy4.1 QPN2/VEC4 MoE Path B (M<=512) + Path C (M>512)
// dual gate/up global-scale test on SM70.
//   - onecat_moe_nvfp4_qpn_prepack converts synthetic RAW constant weights
//     (codes 0x01 -> alternating 0.5/0.0, E4M3 scales 0x38 = 1.0) to QPN2 and
//     VEC4 layouts; all experts identical, input x constant.
//   - M = 1, 4, 512 (Path B) and M = 2048 (Path C) with device dual scales
//     (gate=1.0, up=0.5, down=0.75), host fallback, and legacy single-scale
//     (up NULL/0 -> gate scale).
//   - Expected analytic output: gate=clamp(silu(0.05*384*1.0),10)=10,
//     up=clamp(0.05*384*0.5,+-10)=9.6, h=96; w2 sum = 192*0.5*0.75 = 72;
//     y = 96*72 = 6912; out = y * sum(router weights) (~3.998).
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

constexpr int E = 512, TOPK = 16, H = 1536, ILOCAL = 384;
constexpr size_t kW13CodeB = static_cast<size_t>(E) * (2 * ILOCAL) * (H / 2);
constexpr size_t kW13ScaleB = static_cast<size_t>(E) * (2 * ILOCAL) * (H / 16);
constexpr size_t kW2CodeB = static_cast<size_t>(E) * H * (ILOCAL / 2);
constexpr size_t kW2ScaleB = static_cast<size_t>(E) * H * (ILOCAL / 16);
constexpr size_t kWsBytes = 64u * 1024u * 1024u;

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

struct RunArgs {
  OnecatSession sess;
  OnecatStream stream;
  void* x;
  void* ids;
  void* wts;
  void* out;
  void* ws;
  float wsum;
};

bool run_case(const RunArgs& a, void* w13_c, void* w13_s, void* w2_c,
              void* w2_s, const float* gate_gs, float gate_host,
              const float* up_gs, float up_host, const float* down_gs,
              float down_host, bool vec4, bool raw_layout, int M, float expect_y,
              const char* tag, bool time_it) {
  OnecatMoeNvfp4GroupedDesc gd{};
  gd.hidden_states = a.x;
  gd.w13_codes = w13_c;
  gd.w13_scales = w13_s;
  gd.w13_gscales = gate_gs;
  gd.w13_global_scale_host = gate_host;
  gd.w13_up_gscales = up_gs;
  gd.w13_up_global_scale_host = up_host;
  gd.w2_codes = w2_c;
  gd.w2_scales = w2_s;
  gd.w2_gscales = down_gs;
  gd.w2_global_scale_host = down_host;
  gd.expert_ids = static_cast<const int32_t*>(a.ids);
  gd.expert_weights = static_cast<const float*>(a.wts);
  gd.shared_out = nullptr;
  gd.shared_gate_logits = nullptr;
  gd.output = a.out;
  gd.workspace = a.ws;
  gd.workspace_bytes = kWsBytes;
  gd.num_tokens = M;
  gd.num_experts = E;
  gd.top_k = TOPK;
  gd.hidden_size = H;
  gd.intermediate_size = ILOCAL;
  gd.swiglu_limit = 10.0f;
  gd.layout =
      raw_layout ? ONECAT_LAYOUT_NVFP4_RAW : ONECAT_LAYOUT_NVFP4_QPN2;
  gd.vec4_interleaved = vec4;
  gd.per_expert_scale = nullptr;
  gd.activation = ONECAT_MOE_ACT_SWIGLU;

  CHECK_OK(onecat_stream_sync(a.stream));
  const int iters = time_it ? 5 : 1;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(a.sess, &gd, a.stream));
    CHECK_OK(onecat_stream_sync(a.stream));
  }
  const double ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count() /
      iters;

  std::vector<half> out(static_cast<size_t>(M) * H);
  CHECK_TRUE(onecat_memcpy_d2h_async(out.data(), a.out, out.size() * 2,
                                     a.stream) == ONECAT_OK &&
                 onecat_stream_sync(a.stream) == ONECAT_OK,
             "qpn2 output download");
  float max_rel = 0.0f;
  const float ref = expect_y * a.wsum;
  for (int t = 0; t < M; ++t) {
    for (int d = 0; d < H; ++d) {
      const float got = __half2float(out[static_cast<size_t>(t) * H + d]);
      if (!std::isfinite(got) || std::fabs(got - ref) > 0.01f * std::fabs(ref)) {
        std::fprintf(stderr,
                     "[FAIL] %s M=%d t=%d d=%d got=%f ref=%f (last_error='%s')\n",
                     tag, M, t, d, got, ref, onecat_last_error());
        ++g_failures;
        return false;
      }
      max_rel = std::max(max_rel, std::fabs(got - ref) / std::fabs(ref));
    }
  }
  if (time_it) {
    std::printf("  [PASS] %-22s M=%4d  %8.3f ms/call  max_rel=%.5f\n", tag, M,
                ms, max_rel);
  }
  return true;
}

}  // namespace

bool run_all(OnecatSession sess) {
  OnecatStream st = onecat_session_compute_stream(sess);

  Buf raw_w13c(sess, kW13CodeB), raw_w13s(sess, kW13ScaleB),
      raw_w2c(sess, kW2CodeB), raw_w2s(sess, kW2ScaleB);
  Buf q_w13c(sess, kW13CodeB), q_w13s(sess, kW13ScaleB), q_w2c(sess, kW2CodeB),
      q_w2s(sess, kW2ScaleB);
  Buf v_w13c(sess, kW13CodeB), v_w13s(sess, kW13ScaleB), v_w2c(sess, kW2CodeB),
      v_w2s(sess, kW2ScaleB);
  if (!raw_w13c.p || !raw_w13s.p || !raw_w2c.p || !raw_w2s.p || !q_w13c.p ||
      !q_w13s.p || !q_w2c.p || !q_w2s.p || !v_w13c.p || !v_w13s.p ||
      !v_w2c.p || !v_w2s.p) {
    std::fprintf(stderr, "[FAIL] weight alloc\n");
    return false;
  }
  if (cudaMemset(raw_w13c.p, 0x01, kW13CodeB) != cudaSuccess ||
      cudaMemset(raw_w13s.p, 0x38, kW13ScaleB) != cudaSuccess ||
      cudaMemset(raw_w2c.p, 0x01, kW2CodeB) != cudaSuccess ||
      cudaMemset(raw_w2s.p, 0x38, kW2ScaleB) != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] weight fill\n");
    return false;
  }

  for (int layout = 0; layout < 2; ++layout) {
    const bool vec4 = layout == 1;
    OnecatMoeNvfp4PrepackDesc d13{};
    d13.raw_codes = raw_w13c.p;
    d13.raw_scales = raw_w13s.p;
    d13.dst_qcodes = vec4 ? v_w13c.p : q_w13c.p;
    d13.dst_qscales = vec4 ? v_w13s.p : q_w13s.p;
    d13.num_experts = E;
    d13.n_rows = 2 * ILOCAL;
    d13.k_cols = H;
    d13.vec4_interleaved = vec4;
    d13.is_w13 = true;
    OnecatMoeNvfp4PrepackDesc d2{};
    d2.raw_codes = raw_w2c.p;
    d2.raw_scales = raw_w2s.p;
    d2.dst_qcodes = vec4 ? v_w2c.p : q_w2c.p;
    d2.dst_qscales = vec4 ? v_w2s.p : q_w2s.p;
    d2.num_experts = E;
    d2.n_rows = H;
    d2.k_cols = ILOCAL;
    d2.vec4_interleaved = vec4;
    d2.is_w13 = false;
    OnecatStatus s1 = onecat_moe_nvfp4_qpn_prepack(&d13, st);
    OnecatStatus s2 = onecat_moe_nvfp4_qpn_prepack(&d2, st);
    if (s1 != ONECAT_OK || s2 != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] prepack vec4=%d: %d/%d (%s)\n", (int)vec4,
                   (int)s1, (int)s2, onecat_last_error());
      return false;
    }
    onecat_stream_sync(st);
  }
  std::printf("[PASS] qpn2 + vec4 prepack (w13 %zu/%zu B, w2 %zu/%zu B)\n",
              kW13CodeB, kW13ScaleB, kW2CodeB, kW2ScaleB);

  const int Ms[] = {1, 4, 512, 2048};
  for (int mi = 0; mi < 4; ++mi) {
    const int M = Ms[mi];
    Buf d_x(sess, static_cast<size_t>(M) * H * 2);
    Buf d_ids(sess, static_cast<size_t>(M) * TOPK * 4);
    Buf d_wts(sess, static_cast<size_t>(M) * TOPK * 4);
    Buf d_out(sess, static_cast<size_t>(M) * H * 2);
    Buf d_ws(sess, kWsBytes);
    Buf d_gate_gs(sess, E * 4), d_up_gs(sess, E * 4), d_down_gs(sess, E * 4);
    if (!d_x.p || !d_ids.p || !d_wts.p || !d_out.p || !d_ws.p || !d_gate_gs.p ||
        !d_up_gs.p || !d_down_gs.p) {
      std::fprintf(stderr, "[FAIL] M=%d alloc\n", M);
      return false;
    }
    std::vector<int32_t> ids(static_cast<size_t>(M) * TOPK);
    std::vector<float> wts(static_cast<size_t>(M) * TOPK);
    for (int t = 0; t < M; ++t)
      for (int k = 0; k < TOPK; ++k) {
        ids[static_cast<size_t>(t) * TOPK + k] =
            (k * 29 + (t % 13) * 7) % E;
        wts[static_cast<size_t>(t) * TOPK + k] = 3.998f / TOPK;
      }
    double ws = 0.0;
    for (int k = 0; k < TOPK; ++k) ws += wts[k];
    std::vector<half> xh(static_cast<size_t>(M) * H, __float2half_rn(0.05f));
    std::vector<float> vg(E, 1.0f), vu(E, 0.5f), vd(E, 0.75f);
    CHECK_OK(onecat_memcpy_h2d_async(d_x.p, xh.data(), xh.size() * 2, st));
    CHECK_OK(onecat_memcpy_h2d_async(d_ids.p, ids.data(), ids.size() * 4, st));
    CHECK_OK(onecat_memcpy_h2d_async(d_wts.p, wts.data(), wts.size() * 4, st));
    CHECK_TRUE(upload(d_gate_gs, vg, st) && upload(d_up_gs, vu, st) &&
                   upload(d_down_gs, vd, st),
               "gscale upload");
    CHECK_OK(onecat_stream_sync(st));

    RunArgs a{sess,
              st,
              d_x.p,
              d_ids.p,
              d_wts.p,
              d_out.p,
              d_ws.p,
              static_cast<float>(ws)};
    const float* gg = static_cast<const float*>(d_gate_gs.p);
    const float* ug = static_cast<const float*>(d_up_gs.p);
    const float* dg = static_cast<const float*>(d_down_gs.p);
    const bool do_time = (mi >= 1);
    if (!run_case(a, q_w13c.p, q_w13s.p, q_w2c.p, q_w2s.p, gg, 1.0f, ug, 0.0f,
                  dg, 1.0f, false, false, M, 6912.0f, "qpn2-device-dual", do_time))
      return false;
    if (!run_case(a, q_w13c.p, q_w13s.p, q_w2c.p, q_w2s.p, nullptr, 1.0f,
                  nullptr, 0.5f, nullptr, 0.75f, false, false, M, 6912.0f,
                  "qpn2-host-dual", do_time))
      return false;
    if (!run_case(a, q_w13c.p, q_w13s.p, q_w2c.p, q_w2s.p, nullptr, 1.0f,
                  nullptr, 0.0f, nullptr, 1.0f, false, false, M, 9600.0f,
                  "qpn2-legacy-single", do_time))
      return false;
    if (!run_case(a, raw_w13c.p, raw_w13s.p, raw_w2c.p, raw_w2s.p, gg, 1.0f,
                  ug, 0.0f, dg, 1.0f, false, true, M, 6912.0f,
                  "raw-device-dual", true))
      return 1;
    if (M == 4 || M == 2048) {
      if (!run_case(a, v_w13c.p, v_w13s.p, v_w2c.p, v_w2s.p, gg, 1.0f, ug, 0.0f,
                    dg, 1.0f, true, false, M, 6912.0f, "vec4-device-dual", true))
        return false;
      if (!run_case(a, v_w13c.p, v_w13s.p, v_w2c.p, v_w2s.p, nullptr, 1.0f,
                    nullptr, 0.5f, nullptr, 0.75f, true, false, M, 6912.0f,
                    "vec4-host-dual", true))
        return false;
    }
    std::printf("[PASS] M=%d qpn2 dual-scale%s\n", M,
                (M == 4 || M == 2048) ? " + vec4 dual-scale" : "");
  }
  return g_failures == 0;
}

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  const bool ok = run_all(sess);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (!ok || g_failures != 0) {
    std::printf("test_hy41_qpn2: FAIL (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("test_hy41_qpn2: PASS\n");
  return 0;
}
