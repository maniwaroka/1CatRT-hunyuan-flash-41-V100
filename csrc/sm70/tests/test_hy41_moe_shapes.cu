// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Hy4.1 MoE shape contract test on SM70:
//   router top-16 / E=512 / sigmoid + e_score_bias / norm / scale 3.998
//   NVFP4 RAW grouped forward H=1536, I_local=384, E=512, top_k=16,
//   swiglu_limit=10 with constant synthetic weights (analytic output check).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

constexpr int E = 512, TOPK = 16, H = 1536, ILOCAL = 384;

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

bool test(const Ctx& ctx) {
  const int M = 4;
  std::mt19937 rng(7);
  std::vector<float> logits(M * E), bias(E);
  for (auto& v : logits) v = std::uniform_real_distribution<float>(-2, 2)(rng);
  for (auto& v : bias) v = std::uniform_real_distribution<float>(-0.3f, 0.3f)(rng);

  Buf d_logits(ctx.sess, logits.size() * sizeof(float));
  Buf d_bias(ctx.sess, bias.size() * sizeof(float));
  Buf d_ids(ctx.sess, M * TOPK * sizeof(int32_t));
  Buf d_w(ctx.sess, M * TOPK * sizeof(float));
  CHECK_TRUE(d_logits.p && d_bias.p && d_ids.p && d_w.p, "router alloc");
  CHECK_OK(onecat_memcpy_h2d_async(d_logits.p, logits.data(),
                                   logits.size() * sizeof(float), ctx.stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_bias.p, bias.data(),
                                   bias.size() * sizeof(float), ctx.stream));
  OnecatMoeRouterDesc rd{};
  rd.logits = d_logits.p;
  rd.e_score_bias = static_cast<const float*>(d_bias.p);
  rd.out_expert_ids = static_cast<int32_t*>(d_ids.p);
  rd.out_expert_weights = static_cast<float*>(d_w.p);
  rd.num_tokens = M;
  rd.num_experts = E;
  rd.top_k = TOPK;
  rd.scoring_func = 1;
  rd.norm_topk_prob = true;
  rd.routed_scaling_factor = 3.998f;
  rd.logits_fp32 = true;
  CHECK_OK(onecat_moe_router_topk(&rd, ctx.stream));
  std::vector<int32_t> ids(M * TOPK);
  std::vector<float> w(M * TOPK);
  CHECK_OK(onecat_memcpy_d2h_async(ids.data(), d_ids.p,
                                   ids.size() * sizeof(int32_t), ctx.stream));
  CHECK_OK(onecat_memcpy_d2h_async(w.data(), d_w.p, w.size() * sizeof(float),
                                   ctx.stream));
  CHECK_OK(onecat_stream_sync(ctx.stream));

  for (int t = 0; t < M; ++t) {
    std::vector<float> prob(E);
    for (int e = 0; e < E; ++e) {
      prob[e] = 1.0f / (1.0f + std::exp(-logits[t * E + e]));
    }
    std::vector<int> order(E);
    for (int e = 0; e < E; ++e) order[e] = e;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const float ca = prob[a] + bias[a], cb = prob[b] + bias[b];
      if (ca != cb) return ca > cb;
      return a < b;
    });
    float sum_ref = 0.0f;
    for (int k = 0; k < TOPK; ++k) sum_ref += prob[order[k]];
    std::vector<int> got_ids(TOPK);
    for (int k = 0; k < TOPK; ++k) got_ids[k] = ids[t * TOPK + k];
    std::vector<int> want_ids(order.begin(), order.begin() + TOPK);
    std::sort(got_ids.begin(), got_ids.end());
    std::sort(want_ids.begin(), want_ids.end());
    CHECK_TRUE(got_ids == want_ids, "router top-16 id set mismatch");
    float wsum = 0.0f;
    for (int k = 0; k < TOPK; ++k) wsum += w[t * TOPK + k];
    CHECK_TRUE(std::fabs(wsum - 3.998f) < 1e-3f, "router weight sum != 3.998");
    for (int k = 0; k < TOPK; ++k) {
      const int e = ids[t * TOPK + k];
      const float ref = prob[e] / sum_ref * 3.998f;
      CHECK_TRUE(std::fabs(w[t * TOPK + k] - ref) < 2e-3f,
                 "router weight mismatch");
    }
  }
  std::printf("[PASS] router E=512 top-16 sigmoid+bias+norm*3.998\n");

  // NVFP4 RAW grouped forward: codes 0x01 -> alternating 0.5/0.0; scales 0x38
  // -> E4M3 1.0; global scale 1.0; all experts identical and inputs constant x.
  const size_t w13_code_b = static_cast<size_t>(E) * (2 * ILOCAL) * (H / 2);
  const size_t w13_scale_b = static_cast<size_t>(E) * (2 * ILOCAL) * (H / 16);
  const size_t w2_code_b = static_cast<size_t>(E) * H * (ILOCAL / 2);
  const size_t w2_scale_b = static_cast<size_t>(E) * H * (ILOCAL / 16);
  Buf d_w13c(ctx.sess, w13_code_b), d_w13s(ctx.sess, w13_scale_b),
      d_w2c(ctx.sess, w2_code_b), d_w2s(ctx.sess, w2_scale_b);
  Buf d_x(ctx.sess, M * H * 2), d_out(ctx.sess, M * H * 2);
  Buf d_ws(ctx.sess, 256 * 1024);
  CHECK_TRUE(d_w13c.p && d_w13s.p && d_w2c.p && d_w2s.p && d_x.p &&
                 d_out.p && d_ws.p,
             "moe alloc");
  CHECK_TRUE(cudaMemset(d_w13c.p, 0x01, w13_code_b) == cudaSuccess &&
                 cudaMemset(d_w13s.p, 0x38, w13_scale_b) == cudaSuccess &&
                 cudaMemset(d_w2c.p, 0x01, w2_code_b) == cudaSuccess &&
                 cudaMemset(d_w2s.p, 0x38, w2_scale_b) == cudaSuccess,
             "moe weight fill");
  CHECK_TRUE(cudaDeviceSynchronize() == cudaSuccess, "moe fill sync");
  const float xval = 0.05f;
  std::vector<half> xh(M * H, __float2half_rn(xval));
  CHECK_OK(onecat_memcpy_h2d_async(d_x.p, xh.data(), xh.size() * 2,
                                   ctx.stream));
  Buf d_w13g(ctx.sess, E * 4), d_upg(ctx.sess, E * 4), d_w2g(ctx.sess, E * 4);
  CHECK_TRUE(d_w13g.p && d_upg.p && d_w2g.p, "gscale alloc");
  std::vector<float> h_gate(E, 1.0f), h_up(E, 0.5f), h_down(E, 0.75f);
  CHECK_OK(onecat_memcpy_h2d_async(d_w13g.p, h_gate.data(), E * 4, ctx.stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_upg.p, h_up.data(), E * 4, ctx.stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_w2g.p, h_down.data(), E * 4, ctx.stream));

  // x=0.05; codes 0x01 alternate 0.5/0.0; E4M3 scales 0x38 = 1.0.
  // gate z = 0.05*384*gate_gsc; up z = 0.05*384*up_gsc;
  // h = clamp(silu(z_g), max=10) * clamp(z_u, +-10);
  // y = h * (192 * 0.5 * down_gsc); out = y * sum(router weights).
  auto run = [&](const float* w13_gs, float w13_host, const float* up_gs,
                 float up_host, const float* w2_gs, float w2_host,
                 float expect_y, const char* tag) -> bool {
    OnecatMoeNvfp4GroupedDesc gd{};
    gd.hidden_states = d_x.p;
    gd.w13_codes = d_w13c.p;
    gd.w13_scales = d_w13s.p;
    gd.w13_gscales = w13_gs;
    gd.w13_global_scale_host = w13_host;
    gd.w13_up_gscales = up_gs;
    gd.w13_up_global_scale_host = up_host;
    gd.w2_codes = d_w2c.p;
    gd.w2_scales = d_w2s.p;
    gd.w2_gscales = w2_gs;
    gd.w2_global_scale_host = w2_host;
    gd.expert_ids = static_cast<const int32_t*>(d_ids.p);
    gd.expert_weights = static_cast<const float*>(d_w.p);
    gd.shared_out = nullptr;
    gd.shared_gate_logits = nullptr;
    gd.output = d_out.p;
    gd.workspace = d_ws.p;
    gd.workspace_bytes = 256 * 1024;
    gd.num_tokens = M;
    gd.num_experts = E;
    gd.top_k = TOPK;
    gd.hidden_size = H;
    gd.intermediate_size = ILOCAL;
    gd.swiglu_limit = 10.0f;
    gd.layout = ONECAT_LAYOUT_NVFP4_RAW;
    gd.vec4_interleaved = false;
    gd.per_expert_scale = nullptr;
    gd.activation = ONECAT_MOE_ACT_SWIGLU;
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(ctx.sess, &gd, ctx.stream));
    std::vector<half> out(M * H);
    CHECK_OK(onecat_memcpy_d2h_async(out.data(), d_out.p, out.size() * 2,
                                     ctx.stream));
    CHECK_OK(onecat_stream_sync(ctx.stream));
    for (int t = 0; t < M; ++t) {
      float wsum = 0.0f;
      for (int k = 0; k < TOPK; ++k) wsum += w[t * TOPK + k];
      const float ref = expect_y * wsum;
      for (int d = 0; d < H; ++d) {
        const float got = __half2float(out[t * H + d]);
        if (!std::isfinite(got) || std::fabs(got - ref) > 0.01f * std::fabs(ref)) {
          std::fprintf(stderr, "[FAIL] moe %s t=%d d=%d got=%f ref=%f\n", tag,
                       t, d, got, ref);
          ++g_failures;
          return false;
        }
      }
    }
    return true;
  };
  // Legacy single-scale callers: up NULL/0 follows gate; expect h=100, y=9600.
  if (!run(nullptr, 1.0f, nullptr, 0.0f, nullptr, 1.0f, 9600.0f,
           "legacy-single-scale"))
    return false;
  // Dual device scales: gate 1.0, up 0.5, down 0.75 -> h=96, y=96*72=6912.
  if (!run(static_cast<const float*>(d_w13g.p), 1.0f,
           static_cast<const float*>(d_upg.p), 0.0f,
           static_cast<const float*>(d_w2g.p), 1.0f, 6912.0f, "dual-gscales"))
    return false;
  // Dual host fallback: up host 0.5, down host 0.75 -> same 6912.
  if (!run(nullptr, 1.0f, nullptr, 0.5f, nullptr, 0.75f, 6912.0f,
           "dual-host-fallback"))
    return false;
  std::printf(
      "[PASS] nvfp4 grouped RAW H=1536 I_local=384 E=512 top16 (M=%d) dual "
      "gate/up scales (legacy + device + host fallback)\n",
      M);
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  Ctx ctx{sess, stream};
  const bool ok = test(ctx);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (!ok || g_failures != 0) {
    std::printf("test_hy41_moe_shapes: FAIL (%d)\n", g_failures);
    return 1;
  }
  std::printf("test_hy41_moe_shapes: PASS\n");
  return 0;
}
