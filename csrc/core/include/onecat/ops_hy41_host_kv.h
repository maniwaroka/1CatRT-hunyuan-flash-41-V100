// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash Active Host KV tier (SM70).
//
// The authoritative 100K-context latent KV lives in pinned, UVA-mapped Host RAM:
//   FP16 host geometry (kv_fp8 == 0): per layer li host_pages blocks x
//     [block_size tokens x latent_dim FP16] (1152 B/row; 42-layer page 774,144 B)
//   FP8 host geometry (kv_fp8 == 1): per layer li host_pages blocks x
//     [block_size tokens x latent_dim FP8 E4M3] (576 B/row; 42-layer page 387,072 B)
//   HQ8-like-A host geometry (kv_hq8 == 1): per token 512 cmpr + 64 kpe symmetric
//     int8 [-127,127] with two FP16 scales (max_abs/127 per part, no WHT); per
//     virtual block [codes block_size*576 int8][scales block_size*2 fp16] =
//     block_size*580 B (9,280 B at block16); 42-layer page 389,760 B.
// GPU hot-cache layers always stay FP16 (`[hot_capacity+1][block_size*latent_dim]`
// FP16) so attention/expand kernel interfaces are unchanged; host reads dequantize
// FP8 -> FP16 and host writes quantize FP16 -> FP8 (static scale 1.0, clamp +-448,
// round-to-nearest-even E4M3FN). When kv_fp8==1 the hot mirror is ALWAYS written
// with FP8-dequantized FP16 (never unquantized FP16), so Hot-hit and Host-hit
// reads are bitwise identical once overflow/FP8 is active (cold vs L3-restart
// determinism). Seed rewrites seeded hot rows to their FP8-dequantized value too.
// Fast Path before overflow/host seeding remains exact FP16.
// The GPU keeps a small direct-mapped hot cache of `hot_capacity` blocks per layer
// (`hot_cache` layer slice `[hot_capacity + 1][block_size * latent_dim]` FP16; slot
// `hot_capacity` is the dummy) and a per-layer tag array (`hot_tags[li][slot]`:
// 0 = empty, otherwise `virtual_block + 1`). Kernels read/write the pinned Host RAM
// directly (UVA) so no H2D/D2H staging copies are needed for sparse gather; the hot
// cache avoids most Host traffic for freshly written/SWA blocks.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OnecatHy41HostKvDesc {
  const uint64_t* layer_host_ptrs;  // Device [num_layers] pinned UVA host layer bases
  const uint64_t* layer_hot_ptrs;   // Device [num_layers] GPU hot layer bases
  uint64_t* hot_tags;               // Device [num_layers * hot_capacity]
  int32_t num_layers;               // 42
  int32_t host_pages;               // total virtual blocks (host page count per layer)
  int32_t hot_capacity;             // GPU hot blocks per layer
  int32_t block_size;               // tokens per block (16)
  int32_t latent_dim;               // FP16 elements per token (576)
  int32_t kv_fp8;                   // 0 = FP16 host pages, 1 = FP8 E4M3 host pages
  int32_t kv_hq8;                   // 0 = off, 1 = HQ8-like-A int8+2xFP16-scale host pages
} OnecatHy41HostKvDesc;

// One-time Fast Path -> Overflow transition: copy identity-mapped hot slots
// [0, hot_capacity) of every layer into host pages [0, hot_capacity) and clear the
// hot tag directory. Host pages then hold every live block written before overflow.
// For kv_fp8==1 it quantizes to host FP8 and also rewrites each seeded hot row with
// its FP8-dequantized FP16 value (determinism with later Host reads).
OnecatStatus onecat_hy41_host_kv_seed(const OnecatHy41HostKvDesc* desc,
                                      OnecatStream stream);

// Clears all hot tags (used when the pool drains back to the identity Fast Path).
OnecatStatus onecat_hy41_host_kv_clear_hot(const OnecatHy41HostKvDesc* desc,
                                           OnecatStream stream);

// Overflow write: writes `num_tokens` rows of `src` to the authoritative host page
// for each virtual slot (`slot_mapping[t] = virtual_block * block_size + off`).
// When `allow_hot != 0` (single-token decode step) and the block is hot-eligible
// (`off == 0` starts a hot block; `off > 0` continues one whose tag matches), the
// row is also mirrored into the GPU hot cache. When `allow_hot == 0` (multi-token
// prefill chunk) rows are written to Host RAM only and the block's hot tag is
// cleared; readers fall back to Host RAM.
OnecatStatus onecat_hy41_host_kv_scatter(const OnecatHy41HostKvDesc* desc,
                                         int32_t layer, const void* src,
                                         const int32_t* slot_mapping,
                                         int32_t num_tokens, int32_t allow_hot,
                                         OnecatStream stream);

// Overflow dense gather: out[r] = latent row at position `start_pos + r` for
// r in [0, seq_len - start_pos), resolved through `block_table` (virtual blocks)
// from the GPU hot slot when the tag matches, else directly from the Host page.
// Invalid blocks/positions are zero-filled.
OnecatStatus onecat_hy41_host_kv_gather(const OnecatHy41HostKvDesc* desc,
                                        int32_t layer,
                                        const int32_t* block_table, void* out,
                                        int32_t seq_len, int32_t start_pos,
                                        OnecatStream stream);

// Overflow sparse gather: out[j] = latent row at `positions[j]` (same hot/host
// selection as the dense gather); negative/invalid positions are zero-filled.
OnecatStatus onecat_hy41_host_kv_gather_sparse(
    const OnecatHy41HostKvDesc* desc, int32_t layer,
    const int32_t* block_table, const int32_t* positions, void* out,
    int32_t count, OnecatStream stream);

// ---- Fast-path (overflow inactive) FP16 hot block <-> FP8 prefix/L3 page ----
// One prefix/L3 page is contiguous [num_layers][block_size][latent_dim] FP8 E4M3
// bytes at a pinned UVA-mapped host address (42*16*576 = 387,072 B for Hy4.1).
// The source/destination GPU hot layers are the FP16 layer slices addressed by
// `desc->layer_hot_ptrs`; `block_id` selects the hot block slot in [0, hot_capacity].
// Both ops launch asynchronously on `stream` and do not record an event themselves;
// callers that need completion record an event after the call.
OnecatStatus onecat_hy41_kv_export_hot_to_fp8_page(
    const OnecatHy41HostKvDesc* desc, int32_t block_id,
    void* dst_host_page, OnecatStream stream);

OnecatStatus onecat_hy41_kv_import_fp8_page_to_hot(
    const OnecatHy41HostKvDesc* desc, const void* src_host_page,
    int32_t block_id, OnecatStream stream);

// ---- Fast-path (overflow inactive) FP16 hot block <-> HQ8-like-A page ----
// One prefix/L3 page is contiguous per layer:
//   [codes block_size][576] int8 followed by [scales block_size][2] FP16
//   (scale_cmpr, scale_kpe), layer stride = block_size * 580 B
// (42 * 9,280 = 389,760 B for Hy4.1 block16). Quantization: per token, per part
// (cmpr 512, kpe 64), scale_h = FP16(max_abs/127) computed in FP32; codes use
// FP16-rounded scale in FP32: q = clamp(rn(val/scale_f), -127, 127); dequant =
// half(float(q) * scale_f). All-zero parts use scale=0 and codes=0 (no WHT).
// When kv_hq8==1 the hot cache always holds dequantized values (cold vs L3-restart
// deterministic); fast path before overflow remains exact FP16.
OnecatStatus onecat_hy41_kv_export_hot_to_hq8_page(
    const OnecatHy41HostKvDesc* desc, int32_t block_id,
    void* dst_host_page, OnecatStream stream);

OnecatStatus onecat_hy41_kv_import_hq8_page_to_hot(
    const OnecatHy41HostKvDesc* desc, int32_t block_id,
    const void* src_host_page, OnecatStream stream);

#ifdef __cplusplus
}
#endif
