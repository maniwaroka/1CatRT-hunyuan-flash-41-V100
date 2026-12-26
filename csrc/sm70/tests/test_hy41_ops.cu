// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Standalone SM70 CTest for the Hy4.1 capability ops:
//   - onecat_ihc_pre_fp16 / onecat_ihc_post_fp16 / onecat_ihc_head_fp16
//   - onecat_engram_prepare_rows_fp16 / onecat_engram_inject_fp16
//   - onecat_mla_sink_attn_fp16 (causal, SWA window, sparse sel list, ring)
//   - onecat_hy41_kv_scatter_fp16 / onecat_hy41_kv_gather_fp16
// Each op is checked against a scalar FP32 CPU reference over FP16 inputs.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 / CUDA.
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

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;

  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    if (n > 0) {
      void* raw = nullptr;
      if (onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) {
        ptr = static_cast<T*>(raw);
      }
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool upload(const std::vector<T>& h, OnecatStream st) {
    if (h.empty()) return true;
    return onecat_memcpy_h2d_async(ptr, h.data(), h.size() * sizeof(T), st) ==
           ONECAT_OK;
  }
  bool download(std::vector<T>& h, OnecatStream st) const {
    h.resize(count);
    if (count == 0) return true;
    if (onecat_memcpy_d2h_async(h.data(), ptr, count * sizeof(T), st) !=
        ONECAT_OK)
      return false;
    return onecat_stream_sync(st) == ONECAT_OK;
  }
};

std::mt19937 g_rng(1234);

float randf(float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}

std::vector<half> rand_half(size_t n, float lo, float hi) {
  std::vector<half> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(randf(lo, hi));
  return v;
}

float sigmoidf_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }

bool near(float got, float ref, float atol, float rtol) {
  return std::fabs(got - ref) <= atol + rtol * std::fabs(ref);
}

// ============================================================================
// 1. iHC pre / post / head
// ============================================================================
bool test_ihc(const Ctx& ctx) {
  constexpr int T = 3, HC = 4, H = 64;
  constexpr int flat = HC * H;
  std::vector<half> x = rand_half(T * flat, -1.0f, 1.0f);
  std::vector<float> fn(2 * HC * flat);
  for (auto& v : fn) v = randf(-0.05f, 0.05f);
  std::vector<float> base(2 * HC), scale(2);
  for (auto& v : base) v = randf(-0.5f, 0.5f);
  for (auto& v : scale) v = randf(0.2f, 1.5f);
  const float norm_eps = 1e-5f, hc_eps = 1e-6f, mag = 2.0f;

  DevBuf<half> d_x(ctx.sess, x.size());
  DevBuf<float> d_fn(ctx.sess, fn.size()), d_base(ctx.sess, base.size()),
      d_scale(ctx.sess, scale.size());
  DevBuf<half> d_cur(ctx.sess, T * H);
  DevBuf<float> d_post(ctx.sess, T * HC);
  CHECK_TRUE(d_x.ptr && d_fn.ptr && d_base.ptr && d_scale.ptr && d_cur.ptr &&
                 d_post.ptr,
             "ihc alloc");
  CHECK_TRUE(d_x.upload(x, ctx.stream) && d_fn.upload(fn, ctx.stream) &&
                 d_base.upload(base, ctx.stream) &&
                 d_scale.upload(scale, ctx.stream),
             "ihc upload");

  OnecatIhcPreDesc pre{};
  pre.x = d_x.ptr;
  pre.hc_fn = d_fn.ptr;
  pre.hc_base = d_base.ptr;
  pre.hc_scale = d_scale.ptr;
  pre.cur = d_cur.ptr;
  pre.post = d_post.ptr;
  pre.num_tokens = T;
  pre.hc_mult = HC;
  pre.hidden_size = H;
  pre.norm_eps = norm_eps;
  pre.hc_eps = hc_eps;
  pre.hc_magnitude = mag;
  CHECK_OK(onecat_ihc_pre_fp16(&pre, ctx.stream));

  std::vector<half> got_cur;
  std::vector<float> got_post;
  CHECK_TRUE(d_cur.download(got_cur, ctx.stream) &&
                 d_post.download(got_post, ctx.stream),
             "ihc pre download");

  std::vector<float> ref_pre(T * HC), ref_post(T * HC);
  std::vector<float> ref_cur(T * H);
  for (int t = 0; t < T; ++t) {
    const half* xr = x.data() + t * flat;
    float ss = 0.0f;
    for (int k = 0; k < flat; ++k) {
      const float v = __half2float(xr[k]);
      ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(ss / flat + norm_eps);
    float m[2 * HC] = {};
    for (int k = 0; k < flat; ++k) {
      const float v = __half2float(xr[k]) * inv_rms;
      for (int j = 0; j < 2 * HC; ++j) m[j] += v * fn[j * flat + k];
    }
    for (int h = 0; h < HC; ++h) {
      ref_pre[t * HC + h] = sigmoidf_ref(m[h] * scale[0] + base[h]) + hc_eps;
      ref_post[t * HC + h] =
          mag * sigmoidf_ref(m[HC + h] * scale[1] + base[HC + h]) + hc_eps;
      CHECK_TRUE(near(got_post[t * HC + h], ref_post[t * HC + h], 1e-5f, 1e-5f),
                 "ihc pre post mismatch");
    }
    for (int d = 0; d < H; ++d) {
      float acc = 0.0f;
      for (int h = 0; h < HC; ++h)
        acc += __half2float(xr[h * H + d]) * ref_pre[t * HC + h];
      ref_cur[t * H + d] = acc;
      CHECK_TRUE(near(__half2float(got_cur[t * H + d]), acc, 4e-3f, 4e-3f),
                 "ihc pre cur mismatch");
    }
  }

  // post: x_out = x + y * post
  std::vector<half> y = rand_half(T * H, -1.0f, 1.0f);
  DevBuf<half> d_y(ctx.sess, y.size()), d_xout(ctx.sess, x.size());
  CHECK_TRUE(d_y.upload(y, ctx.stream), "ihc post upload");
  OnecatIhcPostDesc postd{};
  postd.x = d_x.ptr;
  postd.y = d_y.ptr;
  postd.post = d_post.ptr;
  postd.x_out = d_xout.ptr;
  postd.num_tokens = T;
  postd.hc_mult = HC;
  postd.hidden_size = H;
  CHECK_OK(onecat_ihc_post_fp16(&postd, ctx.stream));
  std::vector<half> got_xout;
  CHECK_TRUE(d_xout.download(got_xout, ctx.stream), "ihc post download");
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < HC; ++h)
      for (int d = 0; d < H; ++d) {
        const float ref = __half2float(x[(t * HC + h) * H + d]) +
                          __half2float(y[t * H + d]) * ref_post[t * HC + h];
        const float got = __half2float(got_xout[(t * HC + h) * H + d]);
        CHECK_TRUE(near(got, ref, 4e-3f, 4e-3f), "ihc post mismatch");
      }

  // head
  std::vector<float> hfn(HC * flat);
  for (auto& v : hfn) v = randf(-0.05f, 0.05f);
  std::vector<float> hbase(HC), hscale(1);
  for (auto& v : hbase) v = randf(-0.5f, 0.5f);
  hscale[0] = randf(0.2f, 1.5f);
  DevBuf<float> d_hfn(ctx.sess, hfn.size()), d_hbase(ctx.sess, hbase.size()),
      d_hscale(ctx.sess, hscale.size());
  DevBuf<half> d_out(ctx.sess, T * H);
  CHECK_TRUE(d_hfn.upload(hfn, ctx.stream) &&
                 d_hbase.upload(hbase, ctx.stream) &&
                 d_hscale.upload(hscale, ctx.stream),
             "ihc head upload");
  OnecatIhcHeadDesc hd{};
  hd.x = d_x.ptr;
  hd.hc_fn = d_hfn.ptr;
  hd.hc_base = d_hbase.ptr;
  hd.hc_scale = d_hscale.ptr;
  hd.out = d_out.ptr;
  hd.num_tokens = T;
  hd.hc_mult = HC;
  hd.hidden_size = H;
  hd.norm_eps = norm_eps;
  hd.hc_eps = hc_eps;
  CHECK_OK(onecat_ihc_head_fp16(&hd, ctx.stream));
  std::vector<half> got_h;
  CHECK_TRUE(d_out.download(got_h, ctx.stream), "ihc head download");
  for (int t = 0; t < T; ++t) {
    const half* xr = x.data() + t * flat;
    float ss = 0.0f;
    for (int k = 0; k < flat; ++k) {
      const float v = __half2float(xr[k]);
      ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(ss / flat + norm_eps);
    float pre[HC];
    for (int j = 0; j < HC; ++j) {
      float m = 0.0f;
      for (int k = 0; k < flat; ++k)
        m += __half2float(xr[k]) * inv_rms * hfn[j * flat + k];
      pre[j] = sigmoidf_ref(m * hscale[0] + hbase[j]) + hc_eps;
    }
    for (int d = 0; d < H; ++d) {
      float acc = 0.0f;
      for (int h = 0; h < HC; ++h)
        acc += __half2float(xr[h * H + d]) * pre[h];
      CHECK_TRUE(near(__half2float(got_h[t * H + d]), acc, 4e-3f, 4e-3f),
                 "ihc head mismatch");
    }
  }
  return true;
}

// ============================================================================
// 2. Engram prepare rows + inject
// ============================================================================
bool test_engram(const Ctx& ctx) {
  constexpr int T = 2, HEADS = 16, DIM = 96, ROWB = 100, H = 64, HC = 4;
  constexpr float eps = 1.1920929e-7f;
  std::vector<uint8_t> raw(T * HEADS * ROWB);
  for (int r = 0; r < T * HEADS; ++r) {
    const float sc = 0.001f + 0.0005f * r;
    std::memcpy(raw.data() + r * ROWB, &sc, 4);
    for (int d = 0; d < DIM; ++d) {
      const int8_t code = static_cast<int8_t>(randf(-127.0f, 127.0f));
      raw[r * ROWB + 4 + d] = static_cast<uint8_t>(code);
    }
  }
  std::vector<half> norms = rand_half(HEADS * DIM, 0.5f, 1.5f);
  std::vector<int32_t> valid = {1, 0};
  DevBuf<uint8_t> d_raw(ctx.sess, raw.size());
  DevBuf<half> d_norms(ctx.sess, norms.size()), d_out(ctx.sess, T * HEADS * DIM);
  DevBuf<int32_t> d_valid(ctx.sess, valid.size());
  CHECK_TRUE(d_raw.ptr && d_norms.ptr && d_out.ptr && d_valid.ptr, "engram alloc");
  CHECK_TRUE(d_raw.upload(raw, ctx.stream) &&
                 d_norms.upload(norms, ctx.stream) &&
                 d_valid.upload(valid, ctx.stream),
             "engram upload");
  CHECK_OK(onecat_engram_prepare_rows_fp16(d_raw.ptr, d_norms.ptr, d_valid.ptr,
                                           d_out.ptr, T, ctx.stream));
  std::vector<half> got;
  CHECK_TRUE(d_out.download(got, ctx.stream), "engram prepare download");
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < HEADS; ++h) {
      const uint8_t* row = raw.data() + (t * HEADS + h) * ROWB;
      float sc = 0.0f;
      std::memcpy(&sc, row, 4);
      float ss = 0.0f;
      float v[DIM];
      for (int d = 0; d < DIM; ++d) {
        v[d] = static_cast<float>(static_cast<int8_t>(row[4 + d])) * sc;
        ss += v[d] * v[d];
      }
      const float inv = 1.0f / std::sqrt(ss / DIM + eps);
      for (int d = 0; d < DIM; ++d) {
        const float ref = v[d] * inv * __half2float(norms[h * DIM + d]) *
                          static_cast<float>(valid[t]);
        const float g = __half2float(got[(t * HEADS + h) * DIM + d]);
        CHECK_TRUE(near(g, ref, 4e-3f, 4e-3f), "engram prepare mismatch");
      }
    }

  // inject
  std::vector<half> x = rand_half(T * HC * H, -1.0f, 1.0f);
  std::vector<half> kv = rand_half(T * (HC + 1) * H, -1.0f, 1.0f);
  std::vector<half> nk = rand_half(HC * H, 0.3f, 1.2f);
  std::vector<half> nq = rand_half(HC * H, 0.3f, 1.2f);
  std::vector<half> pg = rand_half(H, 0.3f, 1.2f);
  std::vector<half> phc = rand_half(HC * H, -0.2f, 0.2f);
  std::vector<float> tvalid = {1.0f, 0.0f};
  DevBuf<half> d_xi(ctx.sess, x.size()), d_kv(ctx.sess, kv.size()),
      d_nk(ctx.sess, nk.size()), d_nq(ctx.sess, nq.size()),
      d_pg(ctx.sess, pg.size()), d_phc(ctx.sess, phc.size());
  DevBuf<float> d_tv(ctx.sess, tvalid.size());
  CHECK_TRUE(d_xi.ptr && d_kv.ptr && d_nk.ptr && d_nq.ptr && d_pg.ptr &&
                 d_phc.ptr && d_tv.ptr,
             "engram inject alloc");
  CHECK_TRUE(d_xi.upload(x, ctx.stream) && d_kv.upload(kv, ctx.stream) &&
                 d_nk.upload(nk, ctx.stream) && d_nq.upload(nq, ctx.stream) &&
                 d_pg.upload(pg, ctx.stream) && d_phc.upload(phc, ctx.stream) &&
                 d_tv.upload(tvalid, ctx.stream),
             "engram inject upload");
  OnecatEngramInjectDesc id{};
  id.x_inout = d_xi.ptr;
  id.kv = d_kv.ptr;
  id.norm_key = d_nk.ptr;
  id.norm_query = d_nq.ptr;
  id.pre_gamma = d_pg.ptr;
  id.per_hc_scales = d_phc.ptr;
  id.token_valid = d_tv.ptr;
  id.num_tokens = T;
  id.hc_mult = HC;
  id.hidden_size = H;
  id.norm_eps = eps;
  CHECK_OK(onecat_engram_inject_fp16(&id, ctx.stream));
  std::vector<half> got_xi;
  CHECK_TRUE(d_xi.download(got_xi, ctx.stream), "engram inject download");
  for (int t = 0; t < T; ++t) {
    if (tvalid[t] == 0.0f) {
      for (size_t i = 0; i < HC * H; ++i) {
        CHECK_TRUE(__half2float(got_xi[t * HC * H + i]) ==
                       __half2float(x[t * HC * H + i]),
                   "engram inject skipped token modified");
      }
      continue;
    }
    const half* xr = x.data() + t * HC * H;
    const half* kvr = kv.data() + t * (HC + 1) * H;
    float ssx[HC] = {}, ssk[HC] = {}, ssv = 0.0f;
    for (int c = 0; c < HC; ++c)
      for (int d = 0; d < H; ++d) {
        const float xv = __half2float(xr[c * H + d]);
        const float kvv = __half2float(kvr[c * H + d]);
        ssx[c] += xv * xv;
        ssk[c] += kvv * kvv;
      }
    for (int d = 0; d < H; ++d) {
      const float vv = __half2float(kvr[HC * H + d]);
      ssv += vv * vv;
    }
    float invx[HC], invk[HC];
    for (int c = 0; c < HC; ++c) {
      invx[c] = 1.0f / std::sqrt(ssx[c] / H + eps);
      invk[c] = 1.0f / std::sqrt(ssk[c] / H + eps);
    }
    const float invv = 1.0f / std::sqrt(ssv / H + eps);
    for (int c = 0; c < HC; ++c) {
      float dot = 0.0f;
      for (int d = 0; d < H; ++d) {
        dot += __half2float(xr[c * H + d]) * invx[c] *
               __half2float(kvr[c * H + d]) * invk[c] *
               __half2float(nk[c * H + d]) * __half2float(nq[c * H + d]);
      }
      dot /= std::sqrt(static_cast<float>(H));
      const float mag = std::sqrt(std::max(std::fabs(dot), 1.0e-6f));
      const float gate = sigmoidf_ref(dot < 0.0f ? -mag : mag);
      for (int d = 0; d < H; ++d) {
        const float signal =
            __half2float(kvr[HC * H + d]) * invv * __half2float(pg[d]);
        const float gl = gate + __half2float(phc[c * H + d]);
        const float ref = __half2float(xr[c * H + d]) + signal * gl;
        const float g = __half2float(got_xi[(t * HC + c) * H + d]);
        CHECK_TRUE(near(g, ref, 6e-3f, 6e-3f), "engram inject mismatch");
      }
    }
  }
  return true;
}

// ============================================================================
// 3. MLA sink attention (causal, SWA, sparse list, ring) + KV scatter/gather
// ============================================================================
struct AttnCfg {
  int T, H, S;
  int k_pos_offset, ring_len, window, mask_mode;
  bool use_gate, use_qpos;
  std::vector<int32_t> qpos, sel_count, sel_idx;
  int sel_stride;
};

bool test_attn_case(const Ctx& ctx, const AttnCfg& c, const char* name) {
  constexpr int QK = 256, NOPE = 192, ROPE = 64, V = 256;
  const int qsz = c.T * c.H * QK;
  const int kvsz = c.S * c.H * (NOPE + V);
  std::vector<half> q = rand_half(qsz, -0.5f, 0.5f);
  std::vector<half> kv = rand_half(kvsz, -0.5f, 0.5f);
  std::vector<half> kpe = rand_half(c.S * ROPE, -0.5f, 0.5f);
  std::vector<float> sink(c.H);
  for (auto& v : sink) v = randf(-1.0f, 1.0f);
  std::vector<half> gate = rand_half(qsz, -1.0f, 1.0f);

  DevBuf<half> dq(ctx.sess, q.size()), dkv(ctx.sess, kv.size()),
      dkpe(ctx.sess, kpe.size()), dgate(ctx.sess, gate.size()),
      dout(ctx.sess, qsz);
  DevBuf<float> dsink(ctx.sess, sink.size());
  DevBuf<int32_t> dqp(ctx.sess, std::max<size_t>(1, c.qpos.size()));
  DevBuf<int32_t> dsc(ctx.sess, std::max<size_t>(1, c.sel_count.size()));
  DevBuf<int32_t> dsi(ctx.sess, std::max<size_t>(1, c.sel_idx.size()));
  CHECK_TRUE(dq.ptr && dkv.ptr && dkpe.ptr && dsink.ptr && dout.ptr &&
                 dqp.ptr && dsc.ptr && dsi.ptr,
             "attn alloc");
  CHECK_TRUE(dq.upload(q, ctx.stream) && dkv.upload(kv, ctx.stream) &&
                 dkpe.upload(kpe, ctx.stream) && dsink.upload(sink, ctx.stream),
             "attn upload");
  if (c.use_gate)
    CHECK_TRUE(dgate.upload(gate, ctx.stream), "attn gate upload");
  if (!c.qpos.empty())
    CHECK_TRUE(dqp.upload(c.qpos, ctx.stream), "attn qpos upload");
  if (!c.sel_count.empty()) {
    CHECK_TRUE(dsc.upload(c.sel_count, ctx.stream) &&
                   dsi.upload(c.sel_idx, ctx.stream),
               "attn sel upload");
  }
  const float scale = 1.0f / std::sqrt(256.0f);
  OnecatMlaSinkAttnDesc d{};
  d.q = dq.ptr;
  d.kv_b = dkv.ptr;
  d.k_pe = dkpe.ptr;
  d.sink = dsink.ptr;
  d.gate_logits = c.use_gate ? dgate.ptr : nullptr;
  d.out = dout.ptr;
  d.q_positions = c.use_qpos ? dqp.ptr : nullptr;
  d.sel_idx = (c.mask_mode == 2) ? dsi.ptr : nullptr;
  d.sel_count = (c.mask_mode == 2) ? dsc.ptr : nullptr;
  d.num_tokens = c.T;
  d.num_heads = c.H;
  d.kv_len = c.S;
  d.sel_stride = c.sel_stride;
  d.qk_nope_dim = NOPE;
  d.qk_rope_dim = ROPE;
  d.v_head_dim = V;
  d.k_pos_offset = c.k_pos_offset;
  d.ring_len = c.ring_len;
  d.window = c.window;
  d.mask_mode = c.mask_mode;
  d.scale = scale;
  CHECK_OK(onecat_mla_sink_attn_fp16(&d, ctx.stream));
  std::vector<half> got;
  CHECK_TRUE(dout.download(got, ctx.stream), "attn download");

  float max_err = 0.0f;
  for (int t = 0; t < c.T; ++t) {
    const int qpos = c.use_qpos
                         ? c.qpos[t]
                         : (c.k_pos_offset + c.S - c.T + t);
    std::vector<int> slots;
    if (c.mask_mode == 0) {
      const int end_abs = c.k_pos_offset + c.S - 1;
      int p_lo = c.k_pos_offset, p_hi = std::min(qpos, end_abs);
      if (c.window > 0) p_lo = std::max(p_lo, qpos - c.window + 1);
      p_lo = std::max(p_lo, 0);
      for (int p = p_lo; p <= p_hi; ++p) {
        slots.push_back(c.ring_len > 0 ? (p % c.ring_len)
                                       : (p - c.k_pos_offset));
      }
    } else {
      const int n = std::min(c.sel_count[t], c.sel_stride);
      for (int j = 0; j < n; ++j) {
        const int p = c.sel_idx[t * c.sel_stride + j];
        if (p < c.k_pos_offset || p > c.k_pos_offset + c.S - 1) continue;
        slots.push_back(c.ring_len > 0 ? (p % c.ring_len)
                                       : (p - c.k_pos_offset));
      }
    }
    for (int h = 0; h < c.H; ++h) {
      const half* qr = q.data() + (t * c.H + h) * QK;
      std::vector<float> sc;
      float m = sink[h];
      for (int slot : slots) {
        const half* kr = kv.data() + (slot * c.H + h) * (NOPE + V);
        const half* kp = kpe.data() + slot * ROPE;
        float dot = 0.0f;
        for (int i = 0; i < NOPE; ++i)
          dot += __half2float(qr[i]) * __half2float(kr[i]);
        for (int i = 0; i < ROPE; ++i)
          dot += __half2float(qr[NOPE + i]) * __half2float(kp[i]);
        const float s = dot * scale;
        sc.push_back(s);
        m = std::max(m, s);
      }
      float denom = std::exp(sink[h] - m);
      for (float s : sc) denom += std::exp(s - m);
      for (int d = 0; d < V; ++d) {
        float acc = 0.0f;
        for (size_t j = 0; j < slots.size(); ++j) {
          const half* vr = kv.data() +
                           (slots[j] * c.H + h) * (NOPE + V) + NOPE;
          const float p = std::exp(sc[j] - m) / denom;
          acc += p * __half2float(vr[d]);
        }
        if (c.use_gate) {
          const float g = __half2float(gate[(t * c.H + h) * QK + d]);
          acc *= sigmoidf_ref(g);
        }
        const float g = __half2float(got[(t * c.H + h) * QK + d]);
        max_err = std::max(max_err, std::fabs(g - acc));
        if (!near(g, acc, 8e-3f, 8e-3f)) {
          std::fprintf(stderr,
                       "[FAIL] attn %s t=%d h=%d d=%d got=%f ref=%f\n", name, t,
                       h, d, g, acc);
          ++g_failures;
          return false;
        }
      }
    }
  }
  std::printf("  attn %-12s ok (max_abs=%.5f)\n", name, max_err);
  return true;
}

bool test_attn(const Ctx& ctx) {
  {
    AttnCfg c{};
    c.T = 3;
    c.H = 2;
    c.S = 3;
    c.k_pos_offset = 0;
    c.ring_len = 0;
    c.window = 0;
    c.mask_mode = 0;
    c.use_gate = false;
    c.use_qpos = true;
    c.qpos = {0, 1, 2};
    if (!test_attn_case(ctx, c, "causal")) return false;
  }
  {
    AttnCfg c{};
    c.T = 2;
    c.H = 2;
    c.S = 4;
    c.k_pos_offset = 1;
    c.ring_len = 0;
    c.window = 3;
    c.mask_mode = 0;
    c.use_gate = true;
    c.use_qpos = true;
    c.qpos = {4, 5};
    if (!test_attn_case(ctx, c, "swa-gate")) return false;
  }
  {
    AttnCfg c{};
    c.T = 2;
    c.H = 2;
    c.S = 6;
    c.k_pos_offset = 0;
    c.ring_len = 0;
    c.window = 0;
    c.mask_mode = 2;
    c.use_gate = true;
    c.use_qpos = false;
    c.sel_stride = 4;
    c.sel_count = {3, 2};
    c.sel_idx = {0, 2, 5, 0, 1, 4, 0, 0};
    if (!test_attn_case(ctx, c, "sparse")) return false;
  }
  {
    AttnCfg c{};
    c.T = 1;
    c.H = 2;
    c.S = 3;
    c.k_pos_offset = 3;
    c.ring_len = 3;
    c.window = 0;
    c.mask_mode = 0;
    c.use_gate = false;
    c.use_qpos = true;
    c.qpos = {5};
    if (!test_attn_case(ctx, c, "ring")) return false;
  }
  return true;
}

bool test_kv_ops(const Ctx& ctx) {
  constexpr int ROW = 576;
  std::vector<half> src = rand_half(3 * ROW, -1.0f, 1.0f);
  std::vector<half> cache(8 * ROW, __float2half_rn(0.0f));
  std::vector<int32_t> slot_map = {4, 5, 2};
  DevBuf<half> d_src(ctx.sess, src.size()), d_cache(ctx.sess, cache.size()),
      d_out(ctx.sess, 2 * ROW);
  DevBuf<int32_t> d_map(ctx.sess, slot_map.size()), d_bt(ctx.sess, 2);
  CHECK_TRUE(d_src.ptr && d_cache.ptr && d_out.ptr && d_map.ptr && d_bt.ptr,
             "kv alloc");
  CHECK_TRUE(d_src.upload(src, ctx.stream) && d_cache.upload(cache, ctx.stream) &&
                 d_map.upload(slot_map, ctx.stream),
             "kv upload");
  OnecatHy41KvScatterDesc sc{};
  sc.src = d_src.ptr;
  sc.slot_mapping = d_map.ptr;
  sc.cache = d_cache.ptr;
  sc.num_tokens = 3;
  sc.num_slots = 8;
  CHECK_OK(onecat_hy41_kv_scatter_fp16(&sc, ctx.stream));
  std::vector<half> hcache;
  CHECK_TRUE(d_cache.download(hcache, ctx.stream), "kv scatter download");
  auto row_eq = [&](const half* a, const half* b) {
    for (int i = 0; i < ROW; ++i)
      if (__half2float(a[i]) != __half2float(b[i])) return false;
    return true;
  };
  CHECK_TRUE(row_eq(hcache.data() + 4 * ROW, src.data() + 0 * ROW), "kv slot4");
  CHECK_TRUE(row_eq(hcache.data() + 5 * ROW, src.data() + 1 * ROW), "kv slot5");
  CHECK_TRUE(row_eq(hcache.data() + 2 * ROW, src.data() + 2 * ROW), "kv slot2");
  for (int s : {0, 1, 3, 6, 7})
    for (int i = 0; i < ROW; ++i)
      CHECK_TRUE(__half2float(hcache[s * ROW + i]) == 0.0f, "kv slot overwrite");

  // block_size=2, block_table=[2,1]: logical p0,p1 -> phys 2 (slots 4,5);
  // p2 -> phys 1 (slot 2). Gather p=1..2 -> token1, token2 rows.
  std::vector<int32_t> bt = {2, 1};
  CHECK_TRUE(d_bt.upload(bt, ctx.stream), "kv bt upload");
  OnecatHy41KvGatherDesc ga{};
  ga.cache = d_cache.ptr;
  ga.block_table = d_bt.ptr;
  ga.out = d_out.ptr;
  ga.block_size = 2;
  ga.seq_len = 3;
  ga.start_pos = 1;
  ga.num_slots = 8;
  CHECK_OK(onecat_hy41_kv_gather_fp16(&ga, ctx.stream));
  std::vector<half> hout;
  CHECK_TRUE(d_out.download(hout, ctx.stream), "kv gather download");
  CHECK_TRUE(row_eq(hout.data() + 0 * ROW, src.data() + 1 * ROW), "kv gather 0");
  CHECK_TRUE(row_eq(hout.data() + 1 * ROW, src.data() + 2 * ROW), "kv gather 1");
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
  ok = test_ihc(ctx) && ok;
  std::printf("[%s] ihc pre/post/head\n", ok ? "PASS" : "FAIL");
  bool e = test_engram(ctx);
  ok = e && ok;
  std::printf("[%s] engram prepare/inject\n", e ? "PASS" : "FAIL");
  bool a = test_attn(ctx);
  ok = a && ok;
  std::printf("[%s] mla sink attn\n", a ? "PASS" : "FAIL");
  bool k = test_kv_ops(ctx);
  ok = k && ok;
  std::printf("[%s] kv scatter/gather\n", k ? "PASS" : "FAIL");
  onecat_session_sync(ctx.sess);
  onecat_session_destroy(ctx.sess);
  if (!ok || g_failures != 0) {
    std::printf("test_hy41_ops: FAIL (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("test_hy41_ops: PASS\n");
  return 0;
}
