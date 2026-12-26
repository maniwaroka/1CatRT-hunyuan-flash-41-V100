// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 Capability-Family SM70 C ABI: Multi-Stream
// Hyper-Connection (iHC) pre/post/head and host-gathered int8 row (Engram)
// prepare / injection.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- iHC: four-stream hyper-connection residual mixing (FP16 I/O, FP32 math) ----

typedef struct OnecatIhcPreDesc {
  const void* x;         // [num_tokens, hc_mult, hidden_size] FP16
  const float* hc_fn;    // [2 * hc_mult, hc_mult * hidden_size] F32
  const float* hc_base;  // [2 * hc_mult] F32
  const float* hc_scale; // [2] F32 (scale[0] for pre, scale[1] for post)
  void* cur;             // [num_tokens, hidden_size] FP16
  float* post;           // [num_tokens, hc_mult] F32
  int32_t num_tokens;
  int32_t hc_mult;
  int32_t hidden_size;
  float norm_eps;        // RMSNorm eps over the flat [hc_mult * hidden_size] row
  float hc_eps;          // added to every sigmoid gate
  float hc_magnitude;    // post multiplier (2.0)
} OnecatIhcPreDesc;

OnecatStatus onecat_ihc_pre_fp16(const OnecatIhcPreDesc* desc,
                                 OnecatStream stream);

typedef struct OnecatIhcPostDesc {
  const void* x;     // [num_tokens, hc_mult, hidden_size] FP16 residual
  const void* y;     // [num_tokens, hidden_size] FP16 sublayer output
  const float* post; // [num_tokens, hc_mult] F32
  void* x_out;       // [num_tokens, hc_mult, hidden_size] FP16 (may alias x)
  int32_t num_tokens;
  int32_t hc_mult;
  int32_t hidden_size;
} OnecatIhcPostDesc;

OnecatStatus onecat_ihc_post_fp16(const OnecatIhcPostDesc* desc,
                                  OnecatStream stream);

typedef struct OnecatIhcHeadDesc {
  const void* x;         // [num_tokens, hc_mult, hidden_size] FP16
  const float* hc_fn;    // [hc_mult, hc_mult * hidden_size] F32
  const float* hc_base;  // [hc_mult] F32
  const float* hc_scale; // [1] F32
  void* out;             // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t hc_mult;
  int32_t hidden_size;
  float norm_eps;
  float hc_eps;
} OnecatIhcHeadDesc;

OnecatStatus onecat_ihc_head_fp16(const OnecatIhcHeadDesc* desc,
                                  OnecatStream stream);

// ---- Int8 row tables (Engram): rows of [f32 scale][96 int8 codes], 100 B ----

// raw_rows: [num_tokens * 16, 100] u8 (little-endian F32 scale + 96 int8);
// head_norms: [16, 96] FP16; token_valid: [num_tokens] i32 (0/1);
// out: [num_tokens * 16, 96] FP16 =
//   rms_norm(scale * int8, eps=1.1920929e-7) * head_norms[h] * token_valid[t].
OnecatStatus onecat_engram_prepare_rows_fp16(const uint8_t* raw_rows,
                                             const void* head_norms,
                                             const int32_t* token_valid,
                                             void* out_fp16,
                                             int32_t num_tokens,
                                             OnecatStream stream);

typedef struct OnecatEngramInjectDesc {
  void* x_inout;              // [num_tokens, hc_mult, hidden_size] FP16
  const void* kv;             // [num_tokens, hc_mult + 1, hidden_size] FP16
  const void* norm_key;       // [hc_mult, hidden_size] FP16
  const void* norm_query;     // [hc_mult, hidden_size] FP16
  const void* pre_gamma;      // [hidden_size] FP16
  const void* per_hc_scales;  // [hc_mult, hidden_size] FP16
  const float* token_valid;   // [num_tokens] F32 (1.0 = inject, 0.0 = skip)
  int32_t num_tokens;
  int32_t hc_mult;
  int32_t hidden_size;
  float norm_eps;             // 1.1920929e-7
} OnecatEngramInjectDesc;

// Adds the Engram signal to all hc_mult residual streams of x_inout when
// token_valid[t] > 0: for stream c, dot = sum_d rms(x_c)*rms(key_c)*
// (norm_key[c]*norm_query[c]) / sqrt(hidden_size); gate = sigmoid(copysign(
// sqrt(max(|dot|, 1e-6)), dot)); signal = rms(value) * pre_gamma;
// x_c += signal * (gate + per_hc_scales[c]) in FP32, rounded to FP16.
OnecatStatus onecat_engram_inject_fp16(const OnecatEngramInjectDesc* desc,
                                       OnecatStream stream);

#ifdef __cplusplus
}
#endif
