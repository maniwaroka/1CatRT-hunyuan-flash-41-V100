// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 Capability-Family SM70 C ABI: Compressed IndexPool
// (gated 4-token pooling + interleaved RoPE), per-head score accumulation,
// causal top-pool selection and sparse latent KV gather for DSA layers.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- 1. Gated 4-token group pooling ----
typedef struct OnecatHy41IndexerPoolDesc {
  const void* ik;               // [4 * num_groups, 128] FP16 (token_key_norm output)
  const float* w_value;         // [128, 128] F32 row-major (iv = ik @ w_value^T)
  const float* w_gate;          // [128, 128] F32 row-major (ig = ik @ w_gate^T)
  const float* intra_group_ape; // [4, 128] F32 added to ig before softmax
  const float* key_norm;        // [128] F32 RMSNorm weight after pooling
  const float* cos_sin_cache;   // [max_position, 64] F32 (cos[0..31], sin[32..63])
  void* pooled;                 // [num_groups, 128] FP16 output
  int32_t num_groups;
  int32_t pool_start_index;     // absolute pool index of pooled row 0
  int32_t max_position;
  float eps;                    // RMSNorm eps (1e-5)
} OnecatHy41IndexerPoolDesc;

// One CTA per group. For each channel d: iv/ig over the 4 tokens, softmax over
// the 4 tokens of (ig + ape), weighted sum, RMSNorm * key_norm in FP32, then
// interleaved RoPE on the last 64 dims at position (pool_start_index + g) * 4
// (pair i: dims 64+2i, 64+2i+1; angle from cos_sin_cache at that position).
OnecatStatus onecat_hy41_indexer_pool_fp16(
    const OnecatHy41IndexerPoolDesc* desc, OnecatStream stream);

// ---- 2. Per-head score accumulation ----
typedef struct OnecatHy41IndexerScoreDesc {
  const float* tmp;    // [m, n] F32 raw per-head dot product
  const float* hw;     // [m, 16] F32 head weights (already or not pre-scaled)
  float* scores;       // [m, n] F32 accumulated scores
  int32_t m;
  int32_t n;
  int32_t head_index;  // [0, 16); 0 initializes, >0 accumulates
  float hw_scale;      // multiplied into hw; reference passes 1/sqrt(2048) with
                       // raw head_weight_projection output
} OnecatHy41IndexerScoreDesc;

// scores[m,n] = (head_index == 0 ? 0 : scores[m,n]) +
//               relu(tmp[m,n]) * hw[m, head_index] * hw_scale
OnecatStatus onecat_hy41_indexer_score_accum_fp32(
    const OnecatHy41IndexerScoreDesc* desc, OnecatStream stream);

// Fused 16-head epilogue for small-query (T<=8) decode/verify: tmp is
// [num_queries*16, n_pools] F32 (row = q*16 + head), hw [num_queries, 16] F32;
// scores[q,p] is overwritten with sum_{h=0..15}
//   relu(tmp[(q*16+h),p]) * hw[q,h] * hw_scale
// in sequential head order (single kernel instead of 16 slice copies+gems+epilogues).
typedef struct OnecatHy41IndexerScoreFusedDesc {
  const float* tmp;    // [num_queries*16, n_pools] F32
  const float* hw;     // [num_queries, 16] F32
  float* scores;       // [num_queries, n_pools] F32 (overwritten)
  int32_t num_queries;
  int32_t n_pools;
  float hw_scale;
} OnecatHy41IndexerScoreFusedDesc;

OnecatStatus onecat_hy41_indexer_score_fused_fp32(
    const OnecatHy41IndexerScoreFusedDesc* desc, OnecatStream stream);

// Fused H=16 FP16 HMMA884 score GEMM + weighted ReLU head reduction.
// q: [num_queries, 16, 128] FP16 (roped indexer queries iq)
// keys: [n_pools, 128] FP16 (pooled keys for one DSA layer)
// hw: [num_queries, 16] F32 raw head weights
// scores[q,p] is overwritten with sum_{h=0..15}
//   relu(q[q,h] . keys[p]) * hw[q,h] * hw_scale
// No per-head [T,16,n_pools] FP32 temporary is produced; q and keys must be
// 16-byte aligned.
typedef struct OnecatHy41IndexerScoreHmmaDesc {
  const void* q;        // [num_queries, 16, 128] FP16
  const void* keys;     // [n_pools, 128] FP16
  const float* hw;      // [num_queries, 16] F32
  float* scores;        // [num_queries, n_pools] F32
  int32_t num_queries;
  int32_t n_pools;
  float hw_scale;
} OnecatHy41IndexerScoreHmmaDesc;

OnecatStatus onecat_hy41_indexer_score_hmma_fp16(
    const OnecatHy41IndexerScoreHmmaDesc* desc, OnecatStream stream);

// ---- 3. Causal top-pool selection ----
typedef struct OnecatHy41IndexerSelectDesc {
  const float* scores;       // [num_queries, n_pools] F32
  const int32_t* positions;  // [num_queries] absolute token positions
  int32_t* sel_idx;          // [num_queries, max_sel] INT32 absolute token positions
  int32_t* sel_count;        // [num_queries] INT32
  int32_t num_queries;
  int32_t n_pools;           // total completed pools available
  int32_t max_sel;           // row capacity, e.g. 2048
  int32_t n_top_pool;        // e.g. 511
  int32_t kpool;             // tokens per pool, e.g. 4
} OnecatHy41IndexerSelectDesc;

// For each query with absolute position pos: n_causal = min(n_pools, pos/kpool);
// select top min(n_top_pool, n_causal) causal pools by score (ties: lower pool
// index); emit sorted ascending absolute token positions = selected pools'
// kpool tokens followed by the query's own tail group (pos/kpool)*kpool..pos;
// selected entries are written at sel_idx[m*max_sel .. +sel_count[m]), the
// remaining entries are filled with -1.
OnecatStatus onecat_hy41_indexer_select_fp16(
    const OnecatHy41IndexerSelectDesc* desc, OnecatStream stream);

// ---- 4. Sparse latent KV gather ----
typedef struct OnecatHy41KvGatherSparseDesc {
  const void* cache;           // [num_slots, 576] FP16 latent rows
  const int32_t* block_table;  // [ceil(max_position / block_size)] INT32 physical blocks
  const int32_t* positions;    // [count] absolute token positions
  void* out;                   // [count, 576] FP16
  int32_t count;
  int32_t block_size;
  int32_t num_slots;
} OnecatHy41KvGatherSparseDesc;

// out[j] = cache[block_table[pos / block_size] * block_size + pos % block_size]
// for pos = positions[j]; invalid slots are zero-filled.
OnecatStatus onecat_hy41_kv_gather_sparse_fp16(
    const OnecatHy41KvGatherSparseDesc* desc, OnecatStream stream);

// ---- 5. DFly verify union indices ----
// Compact sparse target-verify helper: each of the T <= 8 rows holds a sorted
// ascending selection list in sel_idx[r*sel_stride .. +cnt) (values < 0 and
// entries j >= cnt are padding), as produced by onecat_hy41_indexer_select_fp16.
// Outputs the sorted unique union of all valid entries (union_pos[0..u)) and,
// for every valid entry, its index into union_pos (row_idx[r][j] = k where
// union_pos[k] == sel_idx[r][j]; -1 for padding / negative / out-of-range j).
// union_count[0] = u (<= num_tokens*sel_stride <= 16384). Deterministic.
// Requirements: 0 <= num_tokens <= 8, sel_stride > 0,
// num_tokens*sel_stride <= 16384, u_cap >= num_tokens*sel_stride, non-null
// pointers. u_cap is the caller's worst-case union capacity.
typedef struct OnecatHy41DflyUnionDesc {
  const int32_t* sel_idx;    // [num_tokens, sel_stride] sorted ascending, -1 padded
  const int32_t* sel_count;  // [num_tokens] valid entries per row
  int32_t* union_pos;        // [u_cap] output: sorted ascending unique token positions
  int32_t* row_idx;          // [num_tokens, sel_stride] output: union index per entry, -1 padding
  int32_t* union_count;      // [1] output: number of unique union entries
  int32_t num_tokens;        // T <= 8
  int32_t sel_stride;        // 2048 (HY41_INDEX_MAX_SEL)
  int32_t u_cap;             // 16384 (= 8*2048) upper bound
} OnecatHy41DflyUnionDesc;

OnecatStatus onecat_hy41_dfly_union_indices(
    const OnecatHy41DflyUnionDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif
