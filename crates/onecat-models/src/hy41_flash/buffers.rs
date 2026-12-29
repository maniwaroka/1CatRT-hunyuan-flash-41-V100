// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash M1 fixed eager scratch, latent-KV cache and step metadata.

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, OnecatStream, Session, attention as ops_attention};
use onecat_plan::{SM70ExecutionPlan, config::KvCodecKind};

use crate::VisionStepInput;
use crate::blocks::{StepDeviceStaging, StepStagingConfig, resolve_max_batch};

use super::tiered_kv::Hy41HostKv;
use super::types::{
    HY41_DENSE_INTER, HY41_DSA_LAYERS, HY41_ENGRAM_HEADS, HY41_ENGRAM_ROW_BYTES, HY41_HIDDEN,
    HY41_HC_MULT, HY41_INDEX_HEAD_DIM, HY41_INDEX_HEADS, HY41_INDEX_KPOOL, HY41_INDEX_MAX_SEL,
    HY41_INDEX_QR_DIM, HY41_INDEX_TOPK, HY41_KV_EXPAND, HY41_KV_LATENT, HY41_LATENT, HY41_LAYERS,
    HY41_V_HEAD, indexer_max_pools, indexer_tile_rows,
};

pub const ENGRAM_CHUNK: usize = 256;
const WORKSPACE_BYTES: usize = 128 * 1024 * 1024;
const KV_RESERVE_BYTES: u64 = 768 * 1024 * 1024;

/// Host copy of the current step metadata needed for eager control flow.
#[derive(Debug, Clone, Default)]
pub struct StepMeta {
    pub num_seqs: usize,
    pub num_tokens: usize,
    pub max_blocks_per_seq: usize,
    pub token_ids: Vec<i32>,
    pub positions: Vec<i32>,
    pub seq_lens: Vec<i32>,
    pub query_start_loc: Vec<i32>,
    pub block_table: Vec<i32>,
    pub state_slots: Vec<i32>,
    /// Per-sequence stable MTP/draft slot (`-1` when the request has no MTP slot); used to
    /// pick the single DFly capture owner when multiple sequences share a step.
    pub mtp_seq_slots: Vec<i32>,
    pub engram_prefix_seeds: Vec<[i32; 3]>,
    /// Logical token index per step token (decoupled from RoPE positions for VLM decode,
    /// where the engine sends `positions = logical + mrope_delta`).
    pub logical_positions: Vec<i32>,
    /// Multimodal images overlapping this prefill chunk (encoded in `forward_impl`).
    pub vision_inputs: Vec<VisionStepInput>,
    /// Non-zero when this step uses the 3D MRoPE rope kernel: plane stride `[3, stride]`
    /// of the staged `d_mrope_rope_positions` table (`0` -> 1D tail-64 rope).
    pub mrope_rope_stride: usize,
    /// Isotropic position delta (`positions - logical`) for pooled-key MRoPE on decode.
    pub pool_delta: i32,
}

/// M1.5 IndexPool buffers (allocated only when `plan.max_context > 2048`), reused across the
/// 12 DSA layers; pooled keys and tail rows are persistent per DSA layer.
pub struct Hy41IndexerBuffers {
    /// F16 `[t_cap, 1024]` normalized `qr` saved before `q_b_proj`.
    pub d_idx_qr: DeviceBuffer,
    /// F16 `[t_cap, 16, 128]` roped indexer queries.
    pub d_idx_iq: DeviceBuffer,
    /// F32 `[t_cap, 16]` raw `head_weight_projection(cur)`.
    pub d_idx_hw: DeviceBuffer,
    /// F16 `[t_cap, 128]` `token_key_projection(cur)` before norm.
    pub d_idx_ik_raw: DeviceBuffer,
    /// F16 `[t_cap, 128]` `rms_norm(ik_raw, token_key_norm)`.
    pub d_idx_ik_norm: DeviceBuffer,
    /// F16 `[t_cap + 4, 128]` old tail rows + current chunk `ik` rows.
    pub d_idx_ik_ext: DeviceBuffer,
    /// F16 `[banks, 12, max_pools, 128]` persistent pooled keys per concurrent sequence
    /// bank and DSA layer (`banks == max_batch`, 1 for single-request serving).
    pub d_idx_pooled: DeviceBuffer,
    /// F16 `[banks, 12, 4, 128]` persistent incomplete-group `ik` rows per bank/layer.
    pub d_idx_tail_ik: DeviceBuffer,
    /// F32 `[tile_rows, max_pools]` additive interleaved query·pooled scores for the
    /// current query-row tile (`tile_rows = max(t_cap / 16, 1)`: selection runs per tile).
    pub d_idx_scores: DeviceBuffer,
    /// I32 `[t_cap, 2048]` selected absolute token positions per query.
    pub d_idx_sel: DeviceBuffer,
    /// I32 `[t_cap]` selected count per query.
    pub d_idx_sel_count: DeviceBuffer,
    /// I32 `[2048]` constant `0..2047`: compact-key mask for the indexer decode path
    /// (`mask_mode=2` over compactly gathered/expanded rows, avoiding a host `sel_count` sync).
    pub d_idx_iota: DeviceBuffer,
    pub max_pools: usize,
    /// Number of per-sequence IndexPool state banks (`max_batch`).
    pub num_banks: usize,
}

impl Hy41IndexerBuffers {
    /// Byte offset of `(bank, layer_slot)` in `d_idx_pooled` layout
    /// `[bank][layer][max_pools][128]` F16.
    #[inline]
    pub fn pooled_layer_offset_bytes(&self, bank: usize, layer_slot: usize) -> usize {
        debug_assert!(bank < self.num_banks);
        ((bank * HY41_DSA_LAYERS.len() + layer_slot) * self.max_pools)
            * HY41_INDEX_HEAD_DIM
            * 2
    }

    /// Byte offset of `(bank, layer_slot)` in `d_idx_tail_ik` layout
    /// `[bank][layer][4][128]` F16.
    #[inline]
    pub fn tail_layer_offset_bytes(&self, bank: usize, layer_slot: usize) -> usize {
        debug_assert!(bank < self.num_banks);
        ((bank * HY41_DSA_LAYERS.len() + layer_slot) * HY41_INDEX_KPOOL)
            * HY41_INDEX_HEAD_DIM
            * 2
    }
}

/// All fixed device buffers of the M1 eager runner (allocated once in `new`).
pub struct Hy41Buffers {
    // Step metadata staging (d_token_ids / d_positions / d_slot_mapping / ...)
    pub step_io: StepDeviceStaging,
    // Hidden / residual streams
    pub d_embed: DeviceBuffer,
    pub d_x: DeviceBuffer,
    pub d_cur: DeviceBuffer,
    pub d_post: DeviceBuffer,
    pub d_sub_out: DeviceBuffer,
    pub d_ar_out: DeviceBuffer,
    pub d_hidden: DeviceBuffer,
    // Attention
    pub d_qr: DeviceBuffer,
    pub d_q: DeviceBuffer,
    pub d_kv_cmpr: DeviceBuffer,
    pub d_kpe: DeviceBuffer,
    pub d_kv_latent: DeviceBuffer,
    pub d_gate: DeviceBuffer,
    pub d_attn_out: DeviceBuffer,
    pub d_kv_gather: DeviceBuffer,
    pub d_kv_cmpr_g: DeviceBuffer,
    pub d_kv_kpe_g: DeviceBuffer,
    pub d_kv_exp_swa: DeviceBuffer,
    pub d_kv_exp_dsa: DeviceBuffer,
    /// Tiled prefill attention selection bitset scratch (mask_mode==2):
    /// `t_cap * ceil(max_context/64) * 8` bytes; unused for causal/window masks.
    pub d_attn_prefill_ws: DeviceBuffer,
    /// Segmented DSA prefill online-softmax scratch: per-segment normalized output
    /// `[t_cap, local_dsa_heads, 256]` F16 + `[t_cap, local_dsa_heads, 2]` (m,l) F32.
    pub d_attn_seg_o: DeviceBuffer,
    pub d_attn_seg_ml: DeviceBuffer,
    /// Running FP32 online-softmax accumulators `[t_cap, local_dsa_heads, 256]` + (m,l).
    pub d_attn_acc_o: DeviceBuffer,
    pub d_attn_acc_ml: DeviceBuffer,
    // MLP / MoE
    pub d_z: DeviceBuffer,
    pub d_y_partial: DeviceBuffer,
    pub d_routed_up: DeviceBuffer,
    pub d_shared_gate_up: DeviceBuffer,
    pub d_shared_gate: DeviceBuffer,
    pub d_shared_h: DeviceBuffer,
    pub d_shared_down: DeviceBuffer,
    pub d_router_logits: DeviceBuffer,
    pub d_expert_ids: DeviceBuffer,
    pub d_expert_weights: DeviceBuffer,
    pub d_dense_gate_up: DeviceBuffer,
    pub d_dense_h: DeviceBuffer,
    pub d_dense_up: DeviceBuffer,
    // LM head
    pub d_lm_in: DeviceBuffer,
    pub d_logits: DeviceBuffer,
    // Engram chunk staging
    pub d_eng_raw: DeviceBuffer,
    pub d_eng_valid_i32: DeviceBuffer,
    pub d_eng_valid_f32: DeviceBuffer,
    pub d_eng_r: DeviceBuffer,
    pub d_eng_proj: DeviceBuffer,
    pub d_eng_kv: DeviceBuffer,
    // Shared GEMM/MoE workspace and padded block table
    pub d_workspace: DeviceBuffer,
    pub d_block_table_padded: DeviceBuffer,
    /// Logical token position per step token (`[t_cap]` i32) for indexer/engram/masks.
    pub d_logical_positions: DeviceBuffer,
    /// 3D MRoPE rope table for the current step (`[3, t_cap]` i32, T/H/W planes).
    pub d_mrope_rope_positions: DeviceBuffer,
    // RoPE cos/sin caches (FP32 [max_pos, 64])
    pub rope_cache_dsa: DeviceBuffer,
    pub rope_cache_swa: DeviceBuffer,
    // M1.5 IndexPool buffers (None when max_context <= 2048; M1 path unchanged)
    pub indexer: Option<Hy41IndexerBuffers>,
    // Latent KV cache [num_layers][hot_slots, 576] FP16 (all virtual blocks when host KV is off)
    pub kv_cache: Vec<DeviceBuffer>,
    /// Active Host KV tier (authoritative Host pages + GPU hot-cache tags) when
    /// `--hicache-gb` expanded Hy41 KV capacity; `None` keeps the pure GPU path.
    pub host_kv: Option<Hy41HostKv>,
    /// Authoritative Host/L3 KV pages are FP8 E4M3 (`--kv-codec fp8`); GPU hot pool and
    /// attention math remain FP16 in both cases.
    pub kv_fp8: bool,
    /// Authoritative Host/L3 KV pages are HQ8-like A (`--kv-codec hq8`/`int8`: per-token
    /// int8 codes + 2 FP16 part scales, no WHT); GPU hot pool and attention remain FP16.
    pub kv_hq8: bool,
    // Geometry
    pub t_cap: usize,
    pub b_cap: usize,
    pub attn_cap_swa: usize,
    pub attn_cap_dsa: usize,
    pub kv_num_slots: usize,
    pub usable_kv_blocks: usize,
    /// GPU L1 hot KV capacity in blocks (`== usable_kv_blocks` when host KV is off;
    /// smaller for the Active Host KV tier so only a small hot pool stays resident).
    pub l1_hot_blocks: usize,
    pub max_blocks_per_seq: usize,
    pub block_size: usize,
    pub max_positions: usize,
    /// Logit-row capacity: `b_cap`, raised to the DFly verify width (8) when the drafter is on.
    pub logit_rows_cap: usize,
}

fn alloc_zero(sess: &Session, nbytes: usize, stream: OnecatStream) -> Result<DeviceBuffer> {
    Ok(sess.alloc_zeroed(nbytes.max(16), stream)?)
}

fn kv_bytes_per_token_all_layers() -> usize {
    HY41_LAYERS * HY41_KV_LATENT * 2
}

/// Resolves a safe usable KV block count from post-weights free VRAM and the plan budget.
pub fn resolve_kv_blocks(
    sess: &Session,
    plan: &SM70ExecutionPlan,
    free_vram_bytes: u64,
    reserved_extra_bytes: u64,
) -> Result<(usize, usize)> {
    let block_size = plan.block_size.max(1);
    let bytes_per_block = block_size * kv_bytes_per_token_all_layers();
    let mut budget = plan.vram.kv_cache_bytes as u64;
    let free = if free_vram_bytes > 0 {
        free_vram_bytes
    } else {
        onecat_ops::device_query(sess.device_id())
            .map(|d| d.free_vram_bytes)
            .unwrap_or(0)
    };
    if free > 0 {
        let safe = free
            .saturating_sub(KV_RESERVE_BYTES)
            .saturating_sub(reserved_extra_bytes);
        if safe < budget {
            budget = safe;
        }
    }
    let blocks = (budget / bytes_per_block as u64) as usize;
    if blocks < 2 {
        bail!(
            "Hy4.1 M1: insufficient free VRAM for latent KV cache ({free} bytes free, plan budget {} bytes)",
            plan.vram.kv_cache_bytes
        );
    }
    Ok((blocks, block_size))
}

impl Hy41Buffers {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        sess: &Session,
        plan: &SM70ExecutionPlan,
        rank: usize,
        theta_dsa: f64,
        theta_swa: f64,
        free_vram_bytes: u64,
        reserved_extra_bytes: u64,
        stream: OnecatStream,
    ) -> Result<Self> {
        if !matches!(
            plan.kv_codec,
            KvCodecKind::Fp16 | KvCodecKind::Fp8E4m3 | KvCodecKind::Int8PerTokenHead
        ) {
            bail!(
                "Hy4.1 supports --kv-codec fp16, fp8_e4m3, or hq8/int8 (HQ8-like A) only (got {:?})",
                plan.kv_codec
            );
        }
        let kv_fp8 = plan.kv_codec == KvCodecKind::Fp8E4m3;
        let kv_hq8 = plan.kv_codec == KvCodecKind::Int8PerTokenHead;
        let host_active = plan.host_kv.active_sparse_enabled();
        if (kv_fp8 || kv_hq8) && !host_active {
            let label = if kv_fp8 {
                "fp8_e4m3"
            } else {
                "hq8|int8 (HQ8-like A)"
            };
            bail!(
                "Hy4.1 --kv-codec {label} stores authoritative Host-KV/L3 pages in FP8/HQ8 \
                 quantized form with an FP16 GPU hot pool and requires an active Host-KV tier \
                 (--hicache-gb > 0 with enough pinned host RAM); pass --kv-codec fp16 for \
                 GPU-only KV"
            );
        }
        let t_cap = plan
            .prefill_chunk
            .max(resolve_max_batch(plan))
            .max(256);
        let b_cap = resolve_max_batch(plan);
        let window = super::types::HY41_SWA_WINDOW;
        let max_positions = plan.max_context.max(4096);
        let indexer_enabled = plan.max_context > super::types::HY41_DSA_CAUSAL_LIMIT;
        let attn_cap_swa = (t_cap + window - 1).min(max_positions).max(window.min(max_positions));
        // With the IndexPool enabled, DSA prefill expands kv_b per key segment (capped at
        // HY41_ATTN_SEG_KEYS; histories longer than one segment use online-softmax
        // accumulation). The M1 causal path keeps its 2048-key cap.
        let attn_cap_dsa = if indexer_enabled {
            plan.max_context.min(super::types::HY41_ATTN_SEG_KEYS)
        } else {
            max_positions.min(super::types::HY41_DSA_CAUSAL_LIMIT)
        };
        let max_blocks_per_seq = plan.max_context.div_ceil(plan.block_size.max(1)) + 1;
        let h = HY41_HIDDEN;
        let f16 = 2usize;
        let block_size = plan.block_size.max(1);

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens: t_cap,
                max_batch: b_cap,
                max_pad_tokens: b_cap.max(1),
                max_blocks_per_seq_cap: max_blocks_per_seq,
                dummy_kv_block: 0,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let d_embed = alloc_zero(sess, t_cap * h * f16, stream)?;
        let d_x = alloc_zero(sess, t_cap * HY41_HC_MULT * h * f16, stream)?;
        let d_cur = alloc_zero(sess, t_cap * h * f16, stream)?;
        let d_post = alloc_zero(sess, t_cap * HY41_HC_MULT * 4, stream)?;
        let d_sub_out = alloc_zero(sess, t_cap * h * f16, stream)?;
        let d_ar_out = alloc_zero(sess, t_cap * h * f16, stream)?;
        let d_hidden = alloc_zero(sess, t_cap * h * f16, stream)?;

        let max_heads = 64 / 4; // local SWA heads
        let d_qr = alloc_zero(sess, t_cap * 1024 * f16, stream)?;
        let d_q = alloc_zero(sess, t_cap * max_heads * 256 * f16, stream)?;
        let d_kv_cmpr = alloc_zero(sess, t_cap * 512 * f16, stream)?;
        let d_kpe = alloc_zero(sess, t_cap * 64 * f16, stream)?;
        let d_kv_latent = alloc_zero(sess, t_cap * HY41_KV_LATENT * f16, stream)?;
        let d_gate = alloc_zero(sess, t_cap * max_heads * 256 * f16, stream)?;
        let d_attn_out = alloc_zero(sess, t_cap * max_heads * 256 * f16, stream)?;
        let kv_cap = attn_cap_swa.max(attn_cap_dsa);
        let d_kv_gather = alloc_zero(sess, kv_cap * HY41_KV_LATENT * f16, stream)?;
        let d_kv_cmpr_g = alloc_zero(sess, kv_cap * 512 * f16, stream)?;
        let d_kv_kpe_g = alloc_zero(sess, kv_cap * 64 * f16, stream)?;
        let d_kv_exp_swa = alloc_zero(sess, attn_cap_swa * max_heads * HY41_KV_EXPAND * f16, stream)?;
        let d_kv_exp_dsa = alloc_zero(sess, attn_cap_dsa * (max_heads / 2) * HY41_KV_EXPAND * f16, stream)?;
        // Row selection bitsets [T, words] plus one compact CTA-union bitset per
        // (qblock, head) for the mask-mode2 sparse union prefill path.
        let prefill_ws_words = max_positions.div_ceil(64);
        let prefill_ws_bytes = t_cap * prefill_ws_words * 8
            + ((t_cap + 95) / 96) * max_heads * prefill_ws_words * 8;
        let d_attn_prefill_ws = alloc_zero(sess, prefill_ws_bytes, stream)?;
        let dsa_heads = max_heads / 2;
        let d_attn_seg_o = alloc_zero(sess, t_cap * dsa_heads * HY41_V_HEAD * 4, stream)?;
        let d_attn_seg_ml = alloc_zero(sess, t_cap * dsa_heads * 2 * 4, stream)?;
        let d_attn_acc_o = alloc_zero(sess, t_cap * dsa_heads * HY41_V_HEAD * 4, stream)?;
        let d_attn_acc_ml = alloc_zero(sess, t_cap * dsa_heads * 2 * 4, stream)?;

        let inter_local = 1536 / 4;
        let dense_inter_local = HY41_DENSE_INTER / 4;
        let d_z = alloc_zero(sess, t_cap * HY41_LATENT * f16, stream)?;
        let d_y_partial = alloc_zero(sess, t_cap * HY41_LATENT * f16, stream)?;
        let d_routed_up = alloc_zero(sess, t_cap * h * f16, stream)?;
        let d_shared_gate_up = alloc_zero(sess, t_cap * 2 * inter_local * f16, stream)?;
        let d_shared_gate = alloc_zero(sess, t_cap * inter_local * f16, stream)?;
        let d_shared_h = alloc_zero(sess, t_cap * inter_local * f16, stream)?;
        let d_shared_down = alloc_zero(sess, t_cap * h * f16, stream)?;
        let d_router_logits = alloc_zero(sess, t_cap * 512 * 4, stream)?;
        let d_expert_ids = alloc_zero(sess, t_cap * 16 * 4, stream)?;
        let d_expert_weights = alloc_zero(sess, t_cap * 16 * 4, stream)?;
        let d_dense_gate_up = alloc_zero(sess, t_cap * 2 * dense_inter_local * f16, stream)?;
        let d_dense_h = alloc_zero(sess, t_cap * dense_inter_local * f16, stream)?;
        let d_dense_up = alloc_zero(sess, t_cap * dense_inter_local * f16, stream)?;

        // DFly target verify computes logits for (k+1) rows per sequence across the batch.
        let logit_rows_cap = b_cap.max(if reserved_extra_bytes > 0 {
            super::dfly::DFLY_MAX_VERIFY_TOTAL
        } else {
            1
        });
        let d_lm_in = alloc_zero(sess, logit_rows_cap * h * f16, stream)?;
        let d_logits = alloc_zero(sess, logit_rows_cap * super::types::HY41_VOCAB * f16, stream)?;

        let engram_row_elems = ENGRAM_CHUNK * HY41_ENGRAM_HEADS;
        let d_eng_raw = alloc_zero(sess, engram_row_elems * HY41_ENGRAM_ROW_BYTES, stream)?;
        let d_eng_valid_i32 = alloc_zero(sess, ENGRAM_CHUNK * 4, stream)?;
        let d_eng_valid_f32 = alloc_zero(sess, ENGRAM_CHUNK * 4, stream)?;
        let d_eng_r = alloc_zero(sess, ENGRAM_CHUNK * (HY41_ENGRAM_HEADS * 96) * f16, stream)?;
        let d_eng_proj = alloc_zero(sess, ENGRAM_CHUNK * h * f16, stream)?;
        let d_eng_kv = alloc_zero(sess, ENGRAM_CHUNK * (HY41_HC_MULT + 1) * h * f16, stream)?;

        // The grouped NVFP4 MoE prefill workspace scales with `num_tokens * top_k`
        // (~16 KiB per token for 16 experts / 384 local intermediate). Keep the
        // legacy 128 MiB floor for <=4096 chunks and grow for larger prefill chunks.
        let workspace_bytes = WORKSPACE_BYTES.max(t_cap.saturating_mul(20 * 1024));
        let d_workspace = alloc_zero(sess, workspace_bytes, stream)?;
        let d_block_table_padded = alloc_zero(sess, b_cap * max_blocks_per_seq * 4, stream)?;
        let d_logical_positions = alloc_zero(sess, t_cap * 4, stream)?;
        let d_mrope_rope_positions = alloc_zero(sess, 3 * t_cap * 4, stream)?;
        let rope_cache_dsa = alloc_zero(sess, max_positions * 64 * 4, stream)?;
        let rope_cache_swa = alloc_zero(sess, max_positions * 64 * 4, stream)?;

        // Initialize interleaved-RoPE cos/sin caches: cache[pos][i] = cos(pos * theta^(-2i/64)),
        // cache[pos][32+i] = sin(...), matching `onecat_rope_apply_tail64_fp16`.
        let max_pos_i32 = max_positions.min(i32::MAX as usize) as i32;
        ops_attention::rope_init_fp64_cache_ex(
            onecat_ops::DeviceMutPtr::from_buf(&rope_cache_dsa),
            max_pos_i32,
            64,
            theta_dsa,
            1.0,
            0,
            stream,
        )?;
        ops_attention::rope_init_fp64_cache_ex(
            onecat_ops::DeviceMutPtr::from_buf(&rope_cache_swa),
            max_pos_i32,
            64,
            theta_swa,
            1.0,
            0,
            stream,
        )?;
        onecat_ops::mem::stream_sync(stream)?;

        let indexer = if indexer_enabled {
            let max_pools = indexer_max_pools(plan.max_context);
            let dsa_layers = HY41_DSA_LAYERS.len();
            let hd = HY41_INDEX_HEAD_DIM;
            let index_tile_rows = indexer_tile_rows(t_cap);
            let d_idx_iota = alloc_zero(sess, HY41_INDEX_MAX_SEL * 4, stream)?;
            let iota: Vec<i32> = (0..HY41_INDEX_MAX_SEL as i32).collect();
            d_idx_iota.copy_from_host_slice(&iota, stream)?;
            Some(Hy41IndexerBuffers {
                d_idx_qr: alloc_zero(sess, t_cap * HY41_INDEX_QR_DIM * f16, stream)?,
                d_idx_iq: alloc_zero(sess, t_cap * HY41_INDEX_TOPK * f16, stream)?,
                d_idx_hw: alloc_zero(sess, t_cap * HY41_INDEX_HEADS * 4, stream)?,
                d_idx_ik_raw: alloc_zero(sess, t_cap * hd * f16, stream)?,
                d_idx_ik_norm: alloc_zero(sess, t_cap * hd * f16, stream)?,
                d_idx_ik_ext: alloc_zero(sess, (t_cap + HY41_INDEX_KPOOL) * hd * f16, stream)?,
                d_idx_pooled: alloc_zero(
                    sess,
                    b_cap * dsa_layers * max_pools * hd * f16,
                    stream,
                )?,
                d_idx_tail_ik: alloc_zero(
                    sess,
                    b_cap * dsa_layers * HY41_INDEX_KPOOL * hd * f16,
                    stream,
                )?,
                d_idx_scores: alloc_zero(sess, index_tile_rows * max_pools * 4, stream)?,
                d_idx_sel: alloc_zero(sess, t_cap * HY41_INDEX_MAX_SEL * 4, stream)?,
                d_idx_sel_count: alloc_zero(sess, t_cap * 4, stream)?,
                d_idx_iota,
                max_pools,
                num_banks: b_cap,
            })
        } else {
            None
        };

        // KV cache is sized last: pure-GPU capacity from actual free VRAM, or the GPU hot
        // pool + pinned Host pages when the Active Host KV tier is enabled.
        //
        // Hy4.1 hot-pool sizing uses the *actual* free VRAM measured here, after weights,
        // vision/Engram/DFly scratch, rope tables, indexer pooled/score buffers and every other
        // non-KV allocation. This keeps long-context (512K/1M) startup safe even though the
        // pre-load planner cannot see the actual indexer/rope scratch, while letting 100K and
        // <=64K contexts use a much larger fast-path/hot window.
        let _ = free_vram_bytes;
        onecat_ops::mem::stream_sync(stream)?;
        let (usable_kv_blocks, l1_hot_blocks) = if host_active {
            let total = plan.host_kv.total_virtual_blocks;
            let total_cap = total.saturating_sub(1);
            let plan_hot = plan
                .host_kv
                .l1_hot_virtual_blocks
                .min(total_cap)
                .max(1);
            let cap = if plan.scheduler.hy41_hot_blocks > 0 {
                plan.scheduler.hy41_hot_blocks.min(total_cap).max(1)
            } else {
                plan_hot
            };
            let per_block = (block_size * HY41_LAYERS * HY41_KV_LATENT * 2) as u64;
            let free_now = onecat_ops::device_query(sess.device_id())
                .map(|d| d.free_vram_bytes)
                .unwrap_or(0);
            // Never shrink below the historical 768-block baseline when the caller did not
            // request a smaller explicit cap; this keeps 1M-FP16 at >=768 blocks.
            let floor = 768usize.min(cap).max(1);
            let hot = if free_now > 0 && per_block > 0 {
                let reserve =
                    (f64::from(plan.scheduler.hy41_hot_reserve_gb) * (1024.0 * 1024.0 * 1024.0))
                        as u64;
                let allowed = (free_now.saturating_sub(reserve) / per_block) as usize;
                allowed.min(cap).max(floor).min(total_cap.max(1))
            } else {
                plan_hot
            };
            (total, hot)
        } else {
            let (blocks, _) = resolve_kv_blocks(sess, plan, 0, reserved_extra_bytes)?;
            (blocks, blocks)
        };
        let kv_num_slots = (l1_hot_blocks + 1) * block_size;
        let mut kv_cache = Vec::with_capacity(HY41_LAYERS);
        for _ in 0..HY41_LAYERS {
            kv_cache.push(alloc_zero(sess, kv_num_slots * HY41_KV_LATENT * f16, stream)?);
        }
        let host_kv = if host_active {
            Some(Hy41HostKv::alloc(
                sess,
                usable_kv_blocks,
                l1_hot_blocks,
                &kv_cache,
                plan.host_kv.kv_replica_group_size,
                rank,
                kv_fp8,
                kv_hq8,
                stream,
            )?)
        } else {
            None
        };
        Ok(Self {
            step_io,
            d_embed,
            d_x,
            d_cur,
            d_post,
            d_sub_out,
            d_ar_out,
            d_hidden,
            d_qr,
            d_q,
            d_kv_cmpr,
            d_kpe,
            d_kv_latent,
            d_gate,
            d_attn_out,
            d_kv_gather,
            d_kv_cmpr_g,
            d_kv_kpe_g,
            d_kv_exp_swa,
            d_kv_exp_dsa,
            d_attn_prefill_ws,
            d_attn_seg_o,
            d_attn_seg_ml,
            d_attn_acc_o,
            d_attn_acc_ml,
            d_z,
            d_y_partial,
            d_routed_up,
            d_shared_gate_up,
            d_shared_gate,
            d_shared_h,
            d_shared_down,
            d_router_logits,
            d_expert_ids,
            d_expert_weights,
            d_dense_gate_up,
            d_dense_h,
            d_dense_up,
            d_lm_in,
            d_logits,
            d_eng_raw,
            d_eng_valid_i32,
            d_eng_valid_f32,
            d_eng_r,
            d_eng_proj,
            d_eng_kv,
            d_workspace,
            d_block_table_padded,
            d_logical_positions,
            d_mrope_rope_positions,
            rope_cache_dsa,
            rope_cache_swa,
            indexer,
            kv_cache,
            host_kv,
            kv_fp8,
            kv_hq8,
            t_cap,
            b_cap,
            attn_cap_swa,
            attn_cap_dsa,
            kv_num_slots,
            usable_kv_blocks,
            l1_hot_blocks,
            max_blocks_per_seq,
            block_size,
            max_positions,
            logit_rows_cap,
        })
    }

    #[inline]
    pub fn logits_ptr(&self) -> *const std::ffi::c_void {
        self.d_logits.as_ptr()
    }

    #[inline]
    pub fn d_workspace_mut(&self) -> onecat_ops::DeviceMutPtr {
        onecat_ops::DeviceMutPtr::from_buf(&self.d_workspace)
    }
}
