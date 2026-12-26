// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Capability-Family SM70 C ABI: MLA Window Ring,
// Per-64-Group INT8 Paged Latent KV, DCP-Sharded HMMA884 Indexer & Candidate
// Pruning, and DCP-Sharded INT8 MLA Attention + LSE/InvRoPE Combine.
#ifndef ONECAT_OPS_ATTENTION_MLA_H
#define ONECAT_OPS_ATTENTION_MLA_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Sliding Window FP16 Ring Prep & Prefill Tail Commit ----

typedef struct OnecatMlaRingPrepDesc {
  void* q_inout;                   // [num_tokens, num_q_heads, head_dim] FP16
  const void* kv_raw_fp16;         // [num_tokens, 512] FP16 (may alias kv_normed_out_fp16)
  const void* kv_norm_w_fp16;      // [512] FP16
  void* kv_normed_out_fp16;        // Optional [num_tokens, 512] FP16
  void* win_ring_fp16;             // Optional [total_slots, win_ring_len, 512] FP16
  const float* cos_sin_cache;      // [max_position, 64] FP32
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t win_ring_len;
  int32_t max_position;
  float norm_eps;
  int32_t direct_ring_write;       // 1: write win_ring directly (max_q_len <= 16); 0: defer to commit
} OnecatMlaRingPrepDesc;

OnecatStatus onecat_attn_mla_ring_prep_fp16(const OnecatMlaRingPrepDesc* desc,
                                            OnecatStream stream);

OnecatStatus onecat_attn_mla_ring_prep_dcp_ag_fp16(
    OnecatComm comm, const OnecatMlaRingPrepDesc* desc, void* q_ag_out_fp16,
    OnecatStream stream);

typedef struct OnecatMlaRingCommitDesc {
  const void* kv_normed_fp16;      // [num_tokens, 512] FP16
  void* win_ring_fp16;             // [total_slots, win_ring_len, 512] FP16
  const int32_t* query_start_loc;  // [num_seqs + 1]
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [num_tokens]
  int32_t num_seqs;
  int32_t window_size;
  int32_t win_ring_len;
} OnecatMlaRingCommitDesc;

OnecatStatus onecat_attn_mla_ring_commit_fp16(
    const OnecatMlaRingCommitDesc* desc, OnecatStream stream);

// ---- Per-64-Group Symmetric INT8 Paged Latent Write & Byte Block Copy ----

typedef struct OnecatPagedLatentInt8WriteDesc {
  const void* src_fp16;            // [num_tokens, dim] FP16
  void* kv_cache_i8;               // [phys_blocks, comp_bs, dim] INT8
  float* kv_scales_fp32;           // [phys_blocks, comp_bs, dim / 64] FP32
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;                   // 1 or 2
  int32_t dim;                     // 512 or 128 (multiple of 64)
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
} OnecatPagedLatentInt8WriteDesc;

OnecatStatus onecat_attn_paged_latent_write_int8(
    const OnecatPagedLatentInt8WriteDesc* desc, OnecatStream stream);

OnecatStatus onecat_kv_block_copy_bytes(void* cache_bytes,
                                        const int32_t* src_vblocks,
                                        const int32_t* dst_vblocks,
                                        int32_t num_pairs,
                                        int32_t bytes_per_block,
                                        int32_t dcp_size, int32_t dcp_rank,
                                        int32_t virtual_dummy_block,
                                        int32_t phys_dummy_block,
                                        OnecatStream stream);

// Generic paged KV block gather (is_scatter == 0: paged -> contiguous) or
// scatter (is_scatter == 1: contiguous -> paged) for cross-node PD KV transfer.
typedef struct OnecatKvBlockTransferDesc {
  void* cache_bytes;         // [phys_blocks, bytes_per_block] paged cache buffer
  void* linear_bytes;        // [num_blocks, bytes_per_block] contiguous staging buffer
  const int32_t* phys_blocks;  // [num_blocks] local physical block IDs (< 0 skipped)
  int32_t num_blocks;
  int32_t bytes_per_block;
  int32_t is_scatter;        // 0: paged -> linear; 1: linear -> paged
} OnecatKvBlockTransferDesc;

OnecatStatus onecat_kv_block_transfer_bytes(
    const OnecatKvBlockTransferDesc* desc, OnecatStream stream);

// ---- DCP-Sharded INT8 HMMA884 MLA Indexer + Two-Stage Candidate Pruning ----

typedef struct OnecatMlaIndexInt8Desc {
  const void* q_idx_fp16;          // [num_rows, idx_heads, 128] or [dcp_size, num_rows, H/dcp, 128]
  const void* k_idx_cache_i8;      // [phys_blocks, page_size_comp, 128] INT8
  const float* k_idx_scales_fp32;  // [phys_blocks, page_size_comp, 2] FP32
  const float* q_weights_fp32;     // [num_rows, idx_heads] or [dcp_size, num_rows, H/dcp]
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* positions;        // [num_rows]
  const int32_t* cand_blocks;      // Optional [num_rows, num_cand_blocks] global 8-tok block IDs
  void* out_scores_fp16;           // [num_rows, score_stride] FP16
  void* out_blk_max_fp16;          // Optional [num_rows, score_stride / 8] FP16 (ratio == 1)
  int32_t* out_owned_lb;           // Mode A: [num_seqs, max_owned_blocks] compacted logical blocks
  int32_t* out_owned_counts;       // Mode A: [num_seqs] count of owned logical blocks
  int32_t num_seqs;
  int32_t num_rows;
  int32_t idx_heads;               // 4, 8, or 32
  int32_t page_size_comp;          // block_size / ratio (8 or 16)
  int32_t max_blocks_per_seq;
  int32_t max_owned_blocks;
  int32_t ratio;                   // 1 or 2
  int32_t max_comp_len;
  int32_t score_stride;
  int32_t num_cand_blocks;         // Mode B count (e.g. 2048); 0 in Mode A
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  int32_t q_is_ag_layout;          // 0: [num_rows, H, 128]; 1: [dcp_size, num_rows, H/dcp, 128]
} OnecatMlaIndexInt8Desc;

OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream);

typedef struct OnecatMlaTopkLocalDesc {
  const void* scores_fp16;         // [num_rows, score_stride] FP16
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* positions;        // [num_rows]
  const int32_t* owned_lb;         // Mode A: [num_seqs, max_owned_blocks]
  const int32_t* owned_counts;     // Mode A: [num_seqs]
  const int32_t* cand_blocks;      // Mode B: [num_rows, num_cand_blocks] (NULL in Mode A)
  int32_t* out_topk_i32;           // Optional [num_rows, topk] global IDs (-1 padded)
  uint64_t* out_pairs_u64;         // Optional [num_rows, topk] packed (ordered_u16 << 32 | id)
  int32_t num_rows;
  int32_t score_stride;
  int32_t max_owned_blocks;
  int32_t page_size_comp;          // 4, 8 or 16 (tokens), or 2 (8-tok blocks when elem_group_size == 8)
  int32_t ratio;                   // 1, 2 or 4 (4: Mode A with elem_group_size 1 only)
  int32_t elem_group_size;         // 1 (tokens) or 8 (8-tok candidate blocks)
  int32_t num_cand_blocks;         // Mode B count (0 in Mode A)
  int32_t topk;                    // 512 or 2048
} OnecatMlaTopkLocalDesc;

OnecatStatus onecat_attn_mla_index_topk_local(
    const OnecatMlaTopkLocalDesc* desc, OnecatStream stream);

OnecatStatus onecat_attn_mla_index_topk_local_pruned(
    const OnecatMlaTopkLocalDesc* desc, const void* blk_max_fp16,
    int32_t blk_max_stride, OnecatStream stream);

typedef struct OnecatMlaTopkMergeDesc {
  const uint64_t* gathered_pairs_u64;  // [dcp_size, num_rows, topk]
  int32_t* out_topk_i32;               // [num_rows, topk] global IDs (-1 padded)
  int32_t num_rows;
  int32_t dcp_size;                    // 2, 4, 8
  int32_t topk;                        // 512 or 2048
  int32_t sort_ascending;              // 1: sort valid global IDs ascending
} OnecatMlaTopkMergeDesc;

OnecatStatus onecat_attn_mla_index_topk_merge(
    const OnecatMlaTopkMergeDesc* desc, OnecatStream stream);

// ---- DCP-Sharded INT8 MLA Attention + FP32 LSE / Sink / InvRoPE Combine ----

typedef struct OnecatMlaDcpInt8AttnDesc {
  const void* q_fp16;              // [dcp_size, num_tokens, local_q_heads, 512] FP16
  const void* win_ring_fp16;       // [total_slots, win_ring_len, 512] FP16
  const void* kv_normed_fp16;      // Optional [total_step_tokens, 512] FP16 (prefill wp >= first_pos)
  const void* comp_cache_i8;       // Optional [phys_blocks, comp_bs, 512] INT8
  const float* comp_scales_fp32;   // Optional [phys_blocks, comp_bs, 8] FP32
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens] (current chunk slice)
  const int32_t* query_start_loc;  // [num_seqs + 1] (full step)
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [total_step_tokens] (full step; chunk begins at token_offset)
  const int32_t* topk_indices;     // Optional [num_tokens, topk] global comp indices
  void* out_local_fp16;            // [dcp_size] slots @ peer_stride_bytes: [num_tokens, local_q_heads, 512]
  float* lse_local_fp32;           // [dcp_size] slots @ peer_stride_bytes: [num_tokens, local_q_heads]
  void* workspace;                 // Split-K scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;
  int32_t num_tokens;
  int32_t token_offset;
  int32_t local_q_heads;
  int32_t head_dim;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;                   // 0, 1, or 2
  int32_t window_size;             // 128
  int32_t win_ring_len;            // 144
  int32_t topk;                    // 512 (or 0 when ratio == 0)
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  float softmax_scale;
} OnecatMlaDcpInt8AttnDesc;

OnecatStatus onecat_attn_mla_dcp_int8(OnecatSession sess,
                                      const OnecatMlaDcpInt8AttnDesc* desc,
                                      OnecatStream stream);

// Direct-P2P fused DCP INT8 MLA attention: exchanges Q and O+LSE directly over
// local full-mesh NVLink inside the kernel (zero AG Q / A2A O+LSE launches or
// staging HBM traffic). `desc->q_fp16` is this rank's local Q slice;
// `desc->out_local_fp16` & `desc->lse_local_fp32` receive all peer partials.
OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* desc, OnecatStream stream);

typedef struct OnecatMlaDcpCombineDesc {
  const void* out_partials_fp16;   // Shard 0 base (stride peer_stride_bytes across shards)
  const float* lse_partials_fp32;  // Shard 0 LSE base (stride peer_stride_bytes across shards)
  const float* attn_sink_fp32;     // [num_q_heads] FP32
  const float* cos_sin_cache;      // Optional [max_position, 64] FP32
  const int32_t* positions;        // [num_tokens] (current chunk slice)
  void* out_fp16;                  // [num_tokens, H, 512] or [2, out_group_stride_tokens, 8, 512]
  int64_t peer_stride_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t num_shards;
  int32_t max_position;
  int32_t group2_layout;
  int32_t out_group_stride_tokens;
  int32_t out_token_offset;
} OnecatMlaDcpCombineDesc;

OnecatStatus onecat_attn_mla_dcp_combine_invrope(
    const OnecatMlaDcpCombineDesc* desc, OnecatStream stream);

OnecatStatus onecat_attn_mla_dcp_int8_ll_fused(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* attn_desc,
    const OnecatMlaDcpCombineDesc* combine_desc, void* precompact_cache_buf,
    int32_t reuse_precompact, OnecatStream stream);

OnecatStatus onecat_attn_mla_idx_rope_qw_dcp_ag(
    OnecatComm comm, const void* q_in_fp16, const void* x_hidden_fp16,
    const void* weights_proj_fp16, const float* cos_sin_cache,
    const int32_t* positions, void* q_ag_out_fp16, float* w_ag_out_fp32,
    int32_t num_tokens, int32_t max_position, float weight_scale,
    OnecatStream stream);

OnecatStatus onecat_attn_mla_dcp_ll_all_gather_u64(
    OnecatComm comm, const uint64_t* src_u64, uint64_t* dst_u64,
    int32_t count_u64, OnecatStream stream);

// ---- DCP-Sharded Token-Sparse MQA/GQA Paged Attention + Exact FP32 LSE ----

typedef struct OnecatDcpTokenSparseMqaDesc {
  const void* q;                   // [num_tokens, num_q_heads, head_dim] FP16
                                   // or [dcp_size, num_tokens, num_q_heads, head_dim] if q_is_ag_layout != 0
  const void* k_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8)
  const void* v_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8)
  const float* k_scales;           // Optional [phys_blocks, block_size, num_kv_heads] FP32 (FP8/INT8 KV)
  const float* v_scales;           // Optional [phys_blocks, block_size, num_kv_heads] FP32 (FP8/INT8 KV)
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* topk_tokens;      // [num_tokens, topk_stride] selected logical token positions (-1 padded)
  const int32_t* token_to_seq;     // Optional [num_tokens] (NULL -> tok / max_q_len if max_q_len > 0 else tok)
  const int32_t* seq_lens;         // [num_seqs] total KV length per sequence
  const int32_t* query_positions;  // Optional [num_tokens] causal max position per query (NULL -> seq_lens only)
  void* out_local;                 // [num_tokens, num_q_heads, head_dim] FP16 (or [dcp_size] slots @ peer_stride_bytes)
  float* lse_local;                // [num_tokens, num_q_heads] FP32 (optional if dcp_size == 1; -INF when 0 keys)
  void* workspace;                 // Optional Split-K FP32 scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;       // 0 = contiguous; >0 = byte stride per sub-rank slot when q_is_ag_layout != 0
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_q_len;               // Used when token_to_seq == NULL
  int32_t top_k;                   // Selected logical token indices per query (e.g. 64..2048)
  int32_t topk_stride;             // Row stride in topk_tokens (<= 0 defaults to top_k)
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;             // Q heads per rank group (e.g. 4 on TP4, 16 on TP1)
  int32_t num_kv_heads;            // KV heads (e.g. 1 for MQA-1; general GQA num_q_heads % num_kv_heads == 0)
  int32_t head_dim;                // 256
  int32_t block_size;              // Paged KV block size (typically 16)
  int32_t dcp_size;                // Power of 2 (1, 2, 4, ...)
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;        // Local physical dummy block mapped from virtual_dummy_block
  int32_t q_is_ag_layout;          // 0: flat [M, Hq, D]; 1: AllGathered [dcp_size, M, Hq, D] + strided peer outputs
  float softmax_scale;
  OnecatKvCodec kv_codec;          // ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, or ONECAT_KV_INT8_PER_TOKEN_HEAD
} OnecatDcpTokenSparseMqaDesc;

OnecatStatus onecat_attn_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream);

// ---- LayerNorm, DSA Indexer Prep & DCP MQA/GQA Paged KV Write ----

typedef struct OnecatLayerNormDesc {
  const void* input;   // [num_tokens, hidden_size] FP16
  const void* weight;  // [hidden_size] FP16
  const void* bias;    // Optional [hidden_size] FP16 (NULL = zero bias)
  void* output;        // [num_tokens, hidden_size] FP16 (may alias input)
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;           // e.g. 1e-6f
} OnecatLayerNormDesc;

OnecatStatus onecat_layernorm_fp16(const OnecatLayerNormDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatDsaIndexerPrepDesc {
  const void* k_raw_fp16;          // [num_tokens, 128] FP16
  const void* k_norm_weight_fp16;  // [128] FP16 (LayerNorm weight)
  const void* k_norm_bias_fp16;    // Optional [128] FP16 (LayerNorm bias)
  const void* weights_raw_fp16;    // Optional [num_tokens, idx_heads] FP16
  void* k_cache_i8;                // [phys_blocks, page_size, 128] INT8 (matches mla_indexer_v4)
  float* k_scales_fp32;            // [phys_blocks, page_size, 2] FP32 (per-64-group symmetric INT8 scale)
  float* q_weights_out_fp32;       // Optional [num_tokens, idx_heads] FP32 (scaled by weights_scale)
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t idx_heads;               // e.g. 4, 8, or 32
  int32_t max_blocks_per_seq;
  int32_t block_size;              // Paged KV block size (e.g. 16 or 64)
  int32_t dcp_size;                // Power of 2 (1, 2, 4, 8)
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;        // Local physical dummy block mapped from virtual_dummy_block
  float norm_eps;                  // e.g. 1e-6f
  float weights_scale;             // e.g. (head_dim * idx_heads)^(-0.5)
} OnecatDsaIndexerPrepDesc;

OnecatStatus onecat_dsa_indexer_prep_int8(const OnecatDsaIndexerPrepDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatDcpMqaKvWriteDesc {
  const void* k_src_fp16;          // [num_tokens, num_kv_heads * head_dim] FP16 (strided via k_row_stride)
  const void* v_src_fp16;          // [num_tokens, num_kv_heads * head_dim] FP16 (strided via v_row_stride)
  void* k_cache;                   // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8; matches dcp_token_sparse_mqa)
  void* v_cache;                   // Same layout as k_cache (matches dcp_token_sparse_mqa)
  float* k_scales;                 // FP8/INT8: [phys_blocks, block_size, num_kv_heads] FP32 (matches dcp_token_sparse_mqa); FP16: NULL
  float* v_scales;                 // Same layout as k_scales
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t k_row_stride;            // Elements per token in k_src_fp16 (<= 0 => num_kv_heads * head_dim)
  int32_t v_row_stride;            // Elements per token in v_src_fp16 (<= 0 => num_kv_heads * head_dim)
  int32_t num_kv_heads;            // KV heads (e.g. 1 for MQA-1)
  int32_t head_dim;                // Head dimension (e.g. 256)
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;
  int32_t kv_codec;                // OnecatKvCodec: ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, ONECAT_KV_INT8_PER_TOKEN_HEAD
  float fp8_amax_floor;            // e.g. 0.0f or 1e-10f
} OnecatDcpMqaKvWriteDesc;

OnecatStatus onecat_dcp_mqa_kv_write(const OnecatDcpMqaKvWriteDesc* desc,
                                     OnecatStream stream);


// ---- MLA Sink Attention & Latent KV Cache (SM70, FP16 I/O) ----

typedef struct OnecatMlaSinkAttnDesc {
  const void* q;              // [num_tokens, num_heads, 256] FP16 (nope 192 + roped pe 64)
  const void* kv_b;           // [kv_len, num_heads, 448] FP16 (k_nope 192 + v 256)
  const void* k_pe;           // [kv_len, 64] FP16 (roped, shared across heads)
  const float* sink;          // [num_heads] F32 (learnable softmax sink logit)
  const void* gate_logits;    // Optional [num_tokens, num_heads, 256] FP16 (sigmoid gate)
  void* out;                  // [num_tokens, num_heads, 256] FP16
  const int32_t* q_positions; // Optional [num_tokens] absolute positions
  const int32_t* sel_idx;     // mask_mode == 2: [num_tokens, sel_stride] absolute key positions
  const int32_t* sel_count;   // mask_mode == 2: [num_tokens] valid entries per row
  int32_t num_tokens;
  int32_t num_heads;
  int32_t kv_len;             // number of valid keys in the buffer
  int32_t sel_stride;         // row stride of sel_idx (mask_mode == 2)
  int32_t qk_nope_dim;        // must be 192
  int32_t qk_rope_dim;        // must be 64
  int32_t v_head_dim;         // must be 256
  int32_t k_pos_offset;       // absolute position of the first valid key
  int32_t ring_len;           // >0: slot(abs_pos) = abs_pos % ring_len; <=0: slot = abs_pos - k_pos_offset
  int32_t window;             // >0: SWA window (allowed q_pos - k_pos < window); 0: no window
  int32_t mask_mode;          // 0 = causal (+window), 2 = explicit sel_idx list
  float scale;                // 1 / sqrt(256)
} OnecatMlaSinkAttnDesc;

// Multi-head MLA scores = (q_nope.k_nope + q_pe.k_pe) * scale in FP32, with a
// per-head learnable sink included in the softmax denominator and dropped from
// the value sum; output = sum_j p_j * v_j (optionally * sigmoid(gate_logits))
// in FP32 -> FP16.
OnecatStatus onecat_mla_sink_attn_fp16(const OnecatMlaSinkAttnDesc* desc,
                                       OnecatStream stream);

// Tiled multi-query prefill variant (tensor-core WMMA): same math/semantics as
// onecat_mla_sink_attn_fp16, one CTA per (head, 64-query tile), K/V tiles
// staged in shared memory, two-pass softmax with the sink in the denominator.
// mask_mode 0 = causal (+window); mask_mode 2 = sparse selection list, in
// which case `workspace` must hold at least
//   num_tokens * ceil((k_pos_offset + kv_len) / 64) * 8 bytes
// for the per-query selection bitset (mask_mode 0 leaves workspace unused).
typedef struct OnecatMlaSinkAttnPrefillDesc {
  const void* q;              // [num_tokens, num_heads, 256] FP16
  const void* kv_b;           // [kv_len, num_heads, 448] FP16 (k_nope 192 + v 256)
  const void* k_pe;           // [kv_len, 64] FP16 (roped, shared across heads)
  const float* sink;          // [num_heads] F32
  const void* gate_logits;    // Optional [num_tokens, num_heads, 256] FP16
  void* out;                  // [num_tokens, num_heads, 256] FP16
  const int32_t* q_positions; // Optional [num_tokens] absolute positions
  const int32_t* sel_idx;     // mask_mode == 2: [num_tokens, sel_stride] absolute key positions
  const int32_t* sel_count;   // mask_mode == 2: [num_tokens] valid entries per row
  void* workspace;            // mask_mode == 2: selection bitset scratch
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t kv_len;
  int32_t sel_stride;
  int32_t qk_nope_dim;        // must be 192
  int32_t qk_rope_dim;        // must be 64
  int32_t v_head_dim;         // must be 256
  int32_t k_pos_offset;
  int32_t ring_len;
  int32_t window;
  int32_t mask_mode;          // 0 = causal (+window), 2 = explicit sel_idx list
  float scale;
} OnecatMlaSinkAttnPrefillDesc;

OnecatStatus onecat_hy41_mla_sink_attn_prefill_fp16(
    const OnecatMlaSinkAttnPrefillDesc* desc, OnecatStream stream);

// Segmented DSA prefill attention (long max_context): one segment of target keys
// [seg_start, seg_start+seg_len) gathered into kv_b/k_pe (kv_len=seg_len,
// k_pos_offset=seg_start). Same math/mask/bit-set contract as the single-call
// prefill kernel, except:
//   * sink is injected only when inject_sink != 0 (first segment): m=sink,l=1;
//     otherwise m=-1e30,l=0 so an empty/no-selected segment is well defined;
//   * gate is NOT applied (gate_logits may be null; output is the normalized
//     ungated segment result in FP32); callers combine segments and apply the
//     gate in onecat_hy41_attn_seg_finalize_fp16;
//   * per-(row,head) online-softmax state is written to seg_ml as [m,l] F32
//     pairs: seg_ml[((q0+row)*num_heads+head)*2 + {0,1}], raw (not normalized).
// Requires num_tokens >= 96 (fast raw-MMA kernel), mask_mode 0 or 2,
// q_positions != nullptr (absolute logical positions), ring_len == 0.
// workspace: same layout as OnecatMlaSinkAttnPrefillDesc; words are computed
// from (k_pos_offset + kv_len - 1), row bitsets at workspace and optional
// per-(qblock,head) union bitsets at workspace + num_tokens*words*8 when
// workspace_bytes >= num_tokens*words*8 + qblocks*num_heads*words*8.
typedef struct OnecatHy41MlaPrefillSegDesc {
  const void* q;              // [num_tokens, num_heads, 256] FP16
  const void* kv_b;           // [kv_len, num_heads, 448] FP16 (segment keys)
  const void* k_pe;           // [kv_len, 64] FP16 (segment keys)
  const float* sink;          // [num_heads] F32
  const void* gate_logits;    // ignored by this kernel (use finalize gate)
  void* out;                  // [num_tokens, num_heads, 256] FP32 normalized
  const int32_t* q_positions; // REQUIRED [num_tokens] absolute logical positions
  const int32_t* sel_idx;     // mask_mode == 2: [num_tokens, sel_stride] absolute positions
  const int32_t* sel_count;   // mask_mode == 2: [num_tokens] valid entries per row
  void* workspace;            // mask_mode == 2: selection bitset scratch
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t kv_len;             // segment length (number of valid keys in kv_b/k_pe)
  int32_t sel_stride;
  int32_t qk_nope_dim;        // must be 192
  int32_t qk_rope_dim;        // must be 64
  int32_t v_head_dim;         // must be 256
  int32_t k_pos_offset;       // absolute position of segment key 0 (= seg_start)
  int32_t ring_len;           // must be 0
  int32_t window;             // >0: SWA window (mask_mode 0)
  int32_t mask_mode;          // 0 = causal (+window), 2 = explicit sel_idx list
  float scale;
  float* seg_ml;              // out [num_tokens, num_heads, 2] F32 (m,l)
  int32_t inject_sink;        // !=0: seed m=sink,l=1; 0: seed m=-1e30,l=0
} OnecatHy41MlaPrefillSegDesc;

OnecatStatus onecat_hy41_mla_sink_attn_prefill_seg_fp16(
    const OnecatHy41MlaPrefillSegDesc* desc, OnecatStream stream);

// Segment combine: acc_o/acc_ml are the running unnormalized online-softmax
// accumulator applied over segments. seg_o is the normalized FP32 output of
// one segment (from onecat_hy41_mla_sink_attn_prefill_seg_fp16); seg_ml its
// raw (m,l) pair. All tensors are [rows, heads, dim] / [rows, heads, 2].
//   reset != 0: acc_o = seg_o * seg_l, acc_ml = seg_ml (empty segment:
//               seg_l<=0 -> acc_o = 0, acc_ml = seg_ml).
//   reset == 0: no-op if seg_l<=0 or seg_m non-finite; else
//               m_new=max(am,sm); a=(am finite)?exp(am-m_new):0; b=exp(sm-m_new);
//               acc_l = al*a + sl*b; acc_o = ao*a + seg_o*sl*b; m=m_new.
typedef struct OnecatHy41AttnSegAccumDesc {
  float* acc_o;               // [rows, heads, dim] F32 unnormalized accumulator
  float* acc_ml;              // [rows, heads, 2] F32 (m,l) accumulator
  const float* seg_o;         // [rows, heads, dim] F32 normalized segment output
  const float* seg_ml;        // [rows, heads, 2] F32 segment (m,l)
  int32_t rows;
  int32_t heads;
  int32_t dim;                // must be 256
  int32_t reset;
} OnecatHy41AttnSegAccumDesc;

OnecatStatus onecat_hy41_attn_seg_accumulate_fp32(
    const OnecatHy41AttnSegAccumDesc* desc, OnecatStream stream);

// Finalize segments: out = FP16((acc_o / acc_l) * sigmoid(gate_logits)) where
// gate_logits is optional (null = no gate), same [rows, heads, dim] layout as
// acc_o; acc_l <= 0 yields 0.
typedef struct OnecatHy41AttnSegFinalizeDesc {
  const float* acc_o;         // [rows, heads, dim] F32
  const float* acc_ml;        // [rows, heads, 2] F32
  const uint16_t* gate_logits;// optional [rows, heads, dim] F16
  uint16_t* out;              // [rows, heads, dim] F16
  int32_t rows;
  int32_t heads;
  int32_t dim;                // must be 256
} OnecatHy41AttnSegFinalizeDesc;

OnecatStatus onecat_hy41_attn_seg_finalize_fp16(
    const OnecatHy41AttnSegFinalizeDesc* desc, OnecatStream stream);

// Latent KV cache rows = 576 FP16 (512 kv_cmpr + 64 roped k_pe).
typedef struct OnecatHy41KvScatterDesc {
  const void* src;              // [num_tokens, 576] FP16
  const int32_t* slot_mapping;  // [num_tokens] INT32 (physical slot; < 0 skipped)
  void* cache;                  // [num_slots, 576] FP16
  int32_t num_tokens;
  int32_t num_slots;            // > 0 enables slot bounds checks
} OnecatHy41KvScatterDesc;

OnecatStatus onecat_hy41_kv_scatter_fp16(const OnecatHy41KvScatterDesc* desc,
                                         OnecatStream stream);

typedef struct OnecatHy41KvGatherDesc {
  const void* cache;           // [num_slots, 576] FP16
  const int32_t* block_table;  // [ceil(seq_len / block_size)] INT32 physical block IDs
  void* out;                   // [seq_len - start_pos, 576] FP16
  int32_t block_size;
  int32_t seq_len;
  int32_t start_pos;
  int32_t num_slots;           // > 0 enables slot bounds checks
} OnecatHy41KvGatherDesc;

// Gathers absolute positions [start_pos, seq_len) into contiguous rows:
// slot = block_table[p / block_size] * block_size + (p % block_size).
OnecatStatus onecat_hy41_kv_gather_fp16(const OnecatHy41KvGatherDesc* desc,
                                        OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_OPS_ATTENTION_MLA_H
