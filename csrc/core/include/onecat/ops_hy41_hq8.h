// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Capability-Family SM70 C ABI: native Hy4.1-flash HQ8-32M
// dense projection `y = x @ W_hq8^T (+ bias)`.
//
// Weight encoding (identical bytes to the `dense.hq8` / HQ8PACK1 payload, no
// re-quantization):
//   codes  [n, k] INT8 row-major, k % 32 == 0
//   scales [n, k/32] FP16 row-major, one scale per 32-element block
// Row r of the decoded weight is `WHT32(codes[r, 32b..32b+32] * scales[r, b])`
// per block, where WHT32 is the normalized 32-point Walsh-Hadamard transform
// (5 butterfly stages then * 1/sqrt(32)). WHT32 is symmetric and orthogonal, so
// the op transforms each 32-element block of the F16 activation once (into
// `workspace`) and multiplies by the scaled codes, agreeing with the inverse-WHT
// dequantized-F16 reference within FP16 rounding.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OnecatHq8GemmDesc {
  const void* input;   // [m, k] FP16 row-major activation
  const void* codes;   // [n, k] INT8 row-major HQ8-32M codes
  const void* scales;  // [n, k/32] FP16 row-major per-32-block scales
  const void* bias;    // optional [n] FP16 (NULL = no bias)
  void* output;        // [m, n] FP16 (or FP32 when out_fp32=true)
  void* workspace;     // scratch: M<=8 stages FP32 WHT-32 (m*k*4 bytes; M=1 fused
                       // WHT+GEMV keeps xr in shared memory but still requires the
                       // same size); M>8 stages FP16 WHT-32 (m*k*2 bytes) plus
                       // optional split-K FP32 partial planes (S*m*n*4 bytes,
                       // 256B-aligned after the xr region).
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  bool out_fp32;
} OnecatHq8GemmDesc;

// Computes out[m, n] = input[m, k] @ W_hq8[n, k]^T (+ bias) in FP32 and writes
// FP16 (or FP32 when out_fp32=true). M=1 uses a single fused WHT-32 + warp-per-row
// GEMV launch with FP32 xr in shared memory; M=2..8 uses FP32-xr WHT + warp-per-row
// GEMV; larger M uses a double-buffered tiled SM70 HMMA kernel with on-the-fly
// codes*scale dequantization in shared memory and split-K for low-CTA shapes.
// Hybrid large-M prefill: when M >= 128, `workspace >= n*k*2` bytes and the
// operands are 16B aligned, the weight shard is dequantized once to a row-major
// FP16 matrix in `workspace` and multiplied through the shared cuBLASLt FP16
// dense op `onecat_gemm_fp16` (FP32 accumulation; bias and FP32 output
// supported). This requires a valid `sess`; if the workspace cannot hold the
// FP16 shard (e.g. replicated lm_head) the op falls back to the HMMA path.
// Requires k % 32 == 0 and workspace >= m*k*4 bytes (M<=8) or m*k*2 bytes (M>8).
OnecatStatus onecat_hq8_gemm_fp16(OnecatSession sess,
                                  const OnecatHq8GemmDesc* desc,
                                  OnecatStream stream);

#ifdef __cplusplus
}
#endif
