// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Standalone SM70 CTest for the native Hy4.1-flash HQ8-32M dense op:
//   onecat_hq8_gemm_fp16 (activation WHT-32 + int8 codes x per-32 fp16 scales GEMM)
//   - GEMV path (M=1..8) and tiled HMMA path (M>8) vs a CPU inverse-WHT dequantized
//     F16 reference and a native-formula FP32 reference, with/without bias, FP16/FP32
//     output, M/N/K tails (k=32, k=96, n=16, n=576, m=9, 42, 64, 65, 130)
//   - argument validation / error paths
//   - cold-cache throughput measurements (decode/lm_head/prefill shapes)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 / CUDA.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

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

constexpr float kInvSqrt32 = 0.17677669529663687f;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct Buf {
  OnecatSession sess;
  void* p = nullptr;
  Buf(OnecatSession s, size_t bytes) : sess(s) {
    if (onecat_vram_alloc(sess, bytes < 16 ? 16 : bytes, &p) != ONECAT_OK)
      p = nullptr;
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

std::mt19937 g_rng(4141);
float randf(float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}
int rand_i8() {
  return std::uniform_int_distribution<int>(-127, 127)(g_rng);
}

// Exact inverse WHT-32 of the HQ8-32M codec (same butterfly order as the packer).
void wht32_ref(float v[32]) {
  for (int bit = 1; bit < 32; bit <<= 1) {
    for (int base = 0; base < 32; base += 2 * bit) {
      for (int j = 0; j < bit; ++j) {
        const float a = v[base + j];
        const float b = v[base + bit + j];
        v[base + j] = a + b;
        v[base + bit + j] = a - b;
      }
    }
  }
  for (int j = 0; j < 32; ++j) v[j] *= kInvSqrt32;
}

struct RefData {
  std::vector<float> w_f32;   // inverse-WHT dequantized weight [n, k] (FP32)
  std::vector<half> w_f16;    // same rounded to FP16 (the F16-dense reference weight)
};

void dequant_ref(const std::vector<int8_t>& codes,
                 const std::vector<half>& scales, int n, int k, RefData& out) {
  const int nb = k / 32;
  out.w_f32.resize(static_cast<size_t>(n) * k);
  out.w_f16.resize(static_cast<size_t>(n) * k);
  for (int r = 0; r < n; ++r) {
    for (int b = 0; b < nb; ++b) {
      const float d = __half2float(scales[static_cast<size_t>(r) * nb + b]);
      float v[32];
      for (int j = 0; j < 32; ++j) {
        v[j] = static_cast<float>(codes[static_cast<size_t>(r) * k + b * 32 + j]) * d;
      }
      wht32_ref(v);
      for (int j = 0; j < 32; ++j) {
        const size_t off = static_cast<size_t>(r) * k + b * 32 + j;
        out.w_f32[off] = v[j];
        out.w_f16[off] = __float2half_rn(v[j]);
      }
    }
  }
}

struct Metrics {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  double mean_abs = 0.0;
  bool finite = true;
};

Metrics compare(const std::vector<float>& got, const std::vector<float>& ref) {
  Metrics m;
  double num = 0.0, den = 0.0, maxa = 0.0, sum = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) m.finite = false;
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += static_cast<double>(ref[i]) * ref[i];
    const double ad = std::fabs(d);
    maxa = std::max(maxa, ad);
    sum += ad;
  }
  m.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  m.max_abs = maxa;
  m.mean_abs = got.empty() ? 0.0 : sum / static_cast<double>(got.size());
  return m;
}

// Builds deterministic random HQ8 weights + F16 input, runs the op, compares against:
//   f16_ref  : F16-rounded inverse-WHT dequantized weight GEMM (the F16 dense reference)
//   native_ref: sum_b d * (q . WHT32(x)) with WHT32(x) computed in FP32 (no FP16 staging)
struct Case {
  const char* name;
  int m, n, k;
  bool bias;
  bool out_fp32;
  uint32_t seed;
};

struct CaseData {
  std::vector<int8_t> codes;
  std::vector<half> scales;
  std::vector<half> x;
  std::vector<half> bias;
  RefData ref;
  std::vector<float> y_f16ref;    // [m, n]
  std::vector<float> y_native;    // [m, n]
};

void build_case(const Case& c, CaseData& d) {
  g_rng.seed(c.seed);
  const int nb = c.k / 32;
  d.codes.resize(static_cast<size_t>(c.n) * c.k);
  for (auto& v : d.codes) v = static_cast<int8_t>(rand_i8());
  d.scales.resize(static_cast<size_t>(c.n) * nb);
  for (auto& v : d.scales) {
    v = __float2half_rn(randf(0.002f, 0.04f));
  }
  d.x.resize(static_cast<size_t>(c.m) * c.k);
  for (auto& v : d.x) v = __float2half_rn(randf(-2.0f, 2.0f));
  d.bias.resize(c.bias ? static_cast<size_t>(c.n) : 0);
  if (c.bias) {
    for (auto& v : d.bias) v = __float2half_rn(randf(-0.5f, 0.5f));
  }
  dequant_ref(d.codes, d.scales, c.n, c.k, d.ref);

  // Native-formula reference: xr = WHT32(x) in FP32 per 32 block.
  std::vector<float> xr(static_cast<size_t>(c.m) * c.k);
  for (int t = 0; t < c.m; ++t) {
    for (int b = 0; b < nb; ++b) {
      float v[32];
      for (int j = 0; j < 32; ++j) {
        v[j] = __half2float(d.x[static_cast<size_t>(t) * c.k + b * 32 + j]);
      }
      wht32_ref(v);
      for (int j = 0; j < 32; ++j) {
        xr[static_cast<size_t>(t) * c.k + b * 32 + j] = v[j];
      }
    }
  }
  d.y_f16ref.assign(static_cast<size_t>(c.m) * c.n, 0.0f);
  d.y_native.assign(static_cast<size_t>(c.m) * c.n, 0.0f);
  for (int t = 0; t < c.m; ++t) {
    for (int r = 0; r < c.n; ++r) {
      double s_ref = 0.0, s_nat = 0.0;
      for (int b = 0; b < nb; ++b) {
        const float sc = __half2float(d.scales[static_cast<size_t>(r) * nb + b]);
        double nb_sum = 0.0;
        for (int j = 0; j < 32; ++j) {
          const size_t off = static_cast<size_t>(r) * c.k + b * 32 + j;
          const float x = __half2float(d.x[static_cast<size_t>(t) * c.k + b * 32 + j]);
          s_ref += static_cast<double>(__half2float(d.ref.w_f16[off])) * x;
          nb_sum += static_cast<double>(d.codes[off]) *
                    xr[static_cast<size_t>(t) * c.k + b * 32 + j];
        }
        s_nat += static_cast<double>(sc) * nb_sum;
      }
      const double bv = c.bias ? __half2float(d.bias[r]) : 0.0;
      d.y_f16ref[static_cast<size_t>(t) * c.n + r] = static_cast<float>(s_ref + bv);
      d.y_native[static_cast<size_t>(t) * c.n + r] = static_cast<float>(s_nat + bv);
    }
  }
}

bool run_case(const Ctx& ctx, const Case& c) {
  CaseData d;
  build_case(c, d);
  const size_t xr_bytes = static_cast<size_t>(c.m) * c.k * (c.m <= 8 ? 4 : 2);
  // Give HMMA cases room for split-K partial planes (8 * m * n * 4 bytes + slack).
  const size_t ws_bytes = xr_bytes +
      (c.m > 8 ? static_cast<size_t>(8) * c.m * c.n * 4 + 1024 : 0);
  const size_t out_bytes = static_cast<size_t>(c.m) * c.n * (c.out_fp32 ? 4 : 2);
  Buf d_x(ctx.sess, d.x.size() * 2), d_codes(ctx.sess, d.codes.size()),
      d_scales(ctx.sess, d.scales.size() * 2),
      d_bias(ctx.sess, std::max<size_t>(d.bias.size() * 2, 16)),
      d_out(ctx.sess, out_bytes), d_ws(ctx.sess, ws_bytes);
  CHECK_TRUE(d_x.p && d_codes.p && d_scales.p && d_bias.p && d_out.p && d_ws.p,
             c.name);
  CHECK_TRUE(upload(d_x, d.x, ctx.stream) && upload(d_codes, d.codes, ctx.stream) &&
                 upload(d_scales, d.scales, ctx.stream) &&
                 (d.bias.empty() || upload(d_bias, d.bias, ctx.stream)),
             "upload");
  OnecatHq8GemmDesc desc{};
  desc.input = d_x.p;
  desc.codes = d_codes.p;
  desc.scales = d_scales.p;
  desc.bias = c.bias ? d_bias.p : nullptr;
  desc.output = d_out.p;
  desc.workspace = d_ws.p;
  desc.workspace_bytes = ws_bytes;
  desc.m = c.m;
  desc.n = c.n;
  desc.k = c.k;
  desc.out_fp32 = c.out_fp32;
  CHECK_OK(onecat_hq8_gemm_fp16(ctx.sess, &desc, ctx.stream));

  std::vector<float> got(static_cast<size_t>(c.m) * c.n);
  if (c.out_fp32) {
    CHECK_TRUE(download(d_out, got, got.size(), ctx.stream), "download f32");
  } else {
    std::vector<half> got_h;
    CHECK_TRUE(download(d_out, got_h, got.size(), ctx.stream), "download f16");
    for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(got_h[i]);
  }
  // For FP16 outputs the reference is rounded to FP16 the same way.
  std::vector<float> ref_f16 = d.y_f16ref;
  if (!c.out_fp32) {
    for (auto& v : ref_f16) v = __half2float(__float2half_rn(v));
  }
  const Metrics m_ref = compare(got, ref_f16);
  const Metrics m_nat = compare(got, d.y_native);
  std::printf(
      "  [%-22s] m=%4d n=%5d k=%4d %s%s | vs f16ref rel=%.3e max=%.3e | vs native rel=%.3e max=%.3e\n",
      c.name, c.m, c.n, c.k, c.bias ? "bias " : "", c.out_fp32 ? "f32" : "f16",
      m_ref.rel_l2, m_ref.max_abs, m_nat.rel_l2, m_nat.max_abs);
  // Tolerance: the kernel rounds W'=q*scale and WHT(x) to FP16 before the FP32-accumulated
  // dot, so its error against the F16-rounded inverse-WHT reference is on the order of
  // FP16 rounding (~1e-3 relative), and against the FP32 native formula ~1e-3 as well.
  CHECK_TRUE(m_ref.finite && m_nat.finite, "finite");
  CHECK_TRUE(m_ref.rel_l2 <= 2.5e-3, "rel L2 vs F16 reference");
  CHECK_TRUE(m_nat.rel_l2 <= 2.5e-3, "rel L2 vs native FP32 reference");
  return true;
}

bool test_error_paths(const Ctx& ctx) {
  Buf dummy(ctx.sess, 1024 * 1024);
  CHECK_TRUE(dummy.p != nullptr, "dummy alloc");
  OnecatHq8GemmDesc d{};
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, nullptr, ctx.stream) == ONECAT_ERR_INVALID_ARG,
             "null desc");
  d.input = dummy.p;
  d.codes = dummy.p;
  d.scales = dummy.p;
  d.output = dummy.p;
  d.workspace = dummy.p;
  d.workspace_bytes = 1u << 20;
  d.m = 1;
  d.n = 16;
  d.k = 48;  // not a multiple of 32
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_ERR_INVALID_ARG,
             "k not multiple of 32");
  d.k = 64;
  // M=1 stages FP32 WHT-32: needs 1*64*4 = 256 bytes; 255 must fail.
  d.workspace_bytes = 255;
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_ERR_INVALID_ARG,
             "workspace too small");
  d.workspace_bytes = 256;
  d.workspace = nullptr;
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_ERR_INVALID_ARG,
             "null workspace");
  d.workspace = dummy.p;
  d.workspace_bytes = 9 * 64 * 2;  // M>8 exact xr bytes: no split-K room -> S=1
  d.m = 9;
  d.n = 16;
  d.k = 64;
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_OK,
             "M>8 HMMA with exact xr workspace (no split-K)");
  d.m = 1;
  d.n = 16;
  d.k = 64;
  d.workspace_bytes = 1 << 20;
  d.codes = nullptr;
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_ERR_INVALID_ARG,
             "null codes");
  d.codes = dummy.p;
  d.m = 0;
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_OK, "m=0 no-op");
  d.m = 1;
  d.n = 0;
  CHECK_TRUE(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream) == ONECAT_OK, "n=0 no-op");
  return true;
}

// Cold-cache throughput measurement (events around a single launch; the WHT kernel is
// included like in production calls). Reports effective code bytes/s and TFLOP/s.
bool bench_shape(const Ctx& ctx, const char* name, int m, int n, int k,
                 bool out_fp32) {
  const int nb = k / 32;
  const size_t xr_bytes = static_cast<size_t>(m) * k * (m <= 8 ? 4 : 2);
  const size_t ws_bytes = std::max<size_t>(xr_bytes, 128u * 1024u * 1024u);
  Buf d_x(ctx.sess, static_cast<size_t>(m) * k * 2),
      d_codes(ctx.sess, static_cast<size_t>(n) * k),
      d_scales(ctx.sess, static_cast<size_t>(n) * nb * 2),
      d_out(ctx.sess, static_cast<size_t>(m) * n * (out_fp32 ? 4 : 2)),
      d_ws(ctx.sess, ws_bytes);
  CHECK_TRUE(d_x.p && d_codes.p && d_scales.p && d_out.p && d_ws.p, name);
  CHECK_OK(onecat_memset_async(d_codes.p, 0x01, static_cast<size_t>(n) * k,
                               ctx.stream));
  OnecatHq8GemmDesc d{};
  d.input = d_x.p;
  d.codes = d_codes.p;
  d.scales = d_scales.p;
  d.output = d_out.p;
  d.workspace = d_ws.p;
  d.workspace_bytes = ws_bytes;
  d.m = m;
  d.n = n;
  d.k = k;
  d.out_fp32 = out_fp32;
  // Warm-up + timed iterations.
  CHECK_OK(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream));
  CHECK_TRUE(onecat_stream_sync(ctx.stream) == ONECAT_OK, "sync");
  constexpr int kIters = 20;
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(ctx.stream);
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  CHECK_TRUE(cudaEventCreate(&ev0) == cudaSuccess &&
                 cudaEventCreate(&ev1) == cudaSuccess,
             "event create");
  CHECK_TRUE(cudaEventRecord(ev0, cu_stream) == cudaSuccess, "record0");
  for (int i = 0; i < kIters; ++i) {
    CHECK_OK(onecat_hq8_gemm_fp16(ctx.sess, &d, ctx.stream));
  }
  CHECK_TRUE(cudaEventRecord(ev1, cu_stream) == cudaSuccess, "record1");
  CHECK_TRUE(cudaEventSynchronize(ev1) == cudaSuccess, "event sync");
  float ms = 0.0f;
  CHECK_TRUE(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess, "elapsed");
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  const double per_ms = ms / kIters;
  const double bytes = static_cast<double>(n) * k + static_cast<double>(n) * nb * 2.0;
  const double gbs = bytes / (per_ms * 1e-3) / 1e9;
  const double tflops =
      (2.0 * static_cast<double>(m) * n * k) / (per_ms * 1e-3) / 1e12;
  std::printf(
      "  [bench %-14s] m=%4d n=%6d k=%4d: %.3f ms  code_BW=%.0f GB/s  %.1f TFLOP/s\n",
      name, m, n, k, per_ms, gbs, tflops);
  return true;
}

}  // namespace

int main() {
  Ctx ctx;
  if (onecat_session_create(0, &ctx.sess) != ONECAT_OK || ctx.sess == nullptr) {
    std::fprintf(stderr, "[FAIL] session create: %s\n", onecat_last_error());
    return 1;
  }
  ctx.stream = onecat_session_compute_stream(ctx.sess);
  if (ctx.stream == nullptr) {
    std::fprintf(stderr, "[FAIL] compute stream unavailable\n");
    return 1;
  }

  bool ok = true;
  std::printf("== HQ8-32M dense op: accuracy vs CPU references ==\n");
  const Case cases[] = {
      // GEMV path (M=1..8), incl. k tail (k=96), n tail (n=16/48), FP32 output.
      {"gemv_m1_small", 1, 16, 32, false, false, 11},
      {"gemv_m1_k96", 1, 48, 96, true, false, 12},
      {"gemv_m1_bias", 1, 576, 512, true, false, 13},
      {"gemv_m1_fp32", 1, 256, 384, true, true, 14},
      {"gemv_m2", 2, 128, 256, false, false, 15},
      {"gemv_m4", 4, 192, 384, true, false, 16},
      {"gemv_m5_fp32", 5, 256, 512, true, true, 17},
      {"gemv_m8", 8, 576, 512, false, false, 18},
      // HMMA path (M>8): token tails, N tails, K tails, bias, FP32 out.
      {"hmma_m9_n16_k32", 9, 16, 32, false, false, 21},
      {"hmma_m9_n48_k96", 9, 48, 96, true, false, 22},
      {"hmma_m42", 42, 128, 256, false, false, 23},
      {"hmma_m64", 64, 128, 512, true, false, 24},
      {"hmma_m65_n576", 65, 576, 512, false, false, 25},
      {"hmma_m127_fp32", 127, 192, 384, true, true, 26},
      {"hmma_m130_n256_k384", 130, 256, 384, false, false, 27},
      {"hmma_m100_bias_fp32", 100, 576, 384, true, true, 28},
      // Hybrid large-M path (M >= 128): dequant-to-FP16 + cuBLASLt FP32-acc GEMM;
      // M <= 127 above still exercises the HMMA (+ split-K) fallback.
      {"hybrid_m128_bias", 128, 256, 384, true, false, 29},
      {"hybrid_m130_fp32_n16", 130, 16, 384, true, true, 30},
      {"hybrid_m257_n192_fp32", 257, 192, 384, true, true, 31},
  };
  for (const Case& c : cases) {
    if (!run_case(ctx, c)) ok = false;
  }
  std::printf("== HQ8-32M dense op: argument validation ==\n");
  if (!test_error_paths(ctx)) ok = false;

  std::printf("== HQ8-32M dense op: cold-cache throughput ==\n");
  if (!bench_shape(ctx, "decode_3072", 1, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "decode_kv_a", 1, 576, 3072, false)) ok = false;
  if (!bench_shape(ctx, "lm_head_m1", 1, 120832, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m64", 64, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m42_n384", 42, 384, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m42_n3072", 42, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m581_n384", 581, 384, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m581_n3072", 581, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m512", 512, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m2048", 2048, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "prefill_m4096", 4096, 3072, 3072, false)) ok = false;
  if (!bench_shape(ctx, "m3_fp32", 3, 3072, 3072, true)) ok = false;
  // Router-shaped FP32 out for the M1 indexer path (m<=8) and multi-token indexer.
  if (!bench_shape(ctx, "indexer_m1_f32", 1, 16, 3072, true)) ok = false;
  if (!bench_shape(ctx, "indexer_m512_f32", 512, 16, 3072, true)) ok = false;

  onecat_session_sync(ctx.sess);
  onecat_session_destroy(ctx.sess);
  if (g_failures != 0 || !ok) {
    std::fprintf(stderr, "[FAIL] test_hy41_hq8: %d failures\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_hy41_hq8: all cases passed\n");
  return 0;
}
