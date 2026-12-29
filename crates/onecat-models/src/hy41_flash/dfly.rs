// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat-loc-exempt: cohesive Hy4.1-flash DFly2.1 drafter state machine, target verify and MTP sync
// 1Cat-vLLM 2.3.0 — Hy4.1-flash DFly2.1 speculative drafter (5 dense MLA layers sharing the
// target KV cache / IndexPool at target layers [25, 29, 33, 37, 41], fuse012 MTP fusion,
// rank-128 logit correction with 7 slot scales, optional confidence head).
//
// Reference math (vLLM `vllm/models/hy_v4/nvidia/dfly.py` + `common/dfly_speculator.py`):
//   block   = embed([bonus, mask × (k-1)]) at positions anchor .. anchor+k-1
//   fused   = eh_proj(cat(enorm(anchor_emb), hnorm(target_hidden)))
//   block[0] += gate * fused ; block[1] += gate1 * fused ; block[2] += gate2 * fused
//   5 × decoder layer (input_layernorm -> MLA(shared target KV + reuse indices) ->
//     residual -> post_attention_layernorm -> dense SwiGLU(9216) -> residual)
//   final_norm(mlp_out + residual)
//   for step s in 0..k:
//     low = slot_scale[s] * down_proj(swiglu(gate_up(cat(hidden_norm(h_s), embed_norm(E(prev))))))
//     logits = lm_head(h_s) + out_proj(low) ; prev = argmax(logits)
//   target verify: target forward on [bonus, draft_0..draft_{k-1}] at anchor..anchor+k.
//
// Everything runs on the existing SM70 ops (no new CUDA kernels):
//   * draft attention gathers a compact union of target-topk history rows + the causal block
//     into `d_kv_gather` via `onecat_hy41_kv_gather_sparse_fp16`; dense causal for anchor<=2048.
//   * `slot_scale` is folded into 7 host-scaled copies of `logit_correction.down_proj`.
//   * fuse012 gate multiplies are applied host-side on the 3 modified block rows once per round.
//   * the draft sampling loop stays on device (argmax -> next embedding lookup); one D2H/round.

use anyhow::{Result, bail};
use std::cell::Cell;
use onecat_ops::hy41_indexer::{dfly_union_indices, indexer_pool_fp16};
use onecat_ops::lm_head::argmax_fp16;
use onecat_ops::mem::{memcpy_d2d_async, memcpy_d2h_slice_async, read_device_vec, stream_sync};
use onecat_ops::mla::{mla_sink_attn_fp16, rope_apply_tail64_fp16};
use onecat_ops::norm_hc::{add_fp16, rms_norm_fp16, silu_and_mul_fp16};
use onecat_ops::tensor::{
    concat_2way_fp16, embedding_lookup_fp16, tensor_slice_copy_fp16,
};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHy41DflyUnionDesc,
    OnecatHy41IndexerPoolDesc, OnecatMlaSinkAttnDesc, OnecatRmsNormDesc,
    OnecatRopeTailDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};
use onecat_plan::ModelConfig;
use onecat_weights::{LoadedTensor, WeightArena};

use crate::LinearWeight;

use super::types::{
    HY41_DSA_LAYERS, HY41_HIDDEN, HY41_INDEX_HEAD_DIM, HY41_INDEX_KPOOL, HY41_INDEX_MAX_SEL,
    HY41_KV_EXPAND, HY41_KV_LATENT, HY41_KV_LORA, HY41_QK_HEAD,
    HY41_QK_NOPE, HY41_QK_ROPE, HY41_Q_LORA, HY41_V_HEAD, HY41_VOCAB, Hy41Dims, Hy41Linear,
    f16_to_f32,
};
use super::weights::Hy41AttnWeights;

pub(super) const DFLY_LAYERS: usize = 5;
/// Target KV/IndexPool layers each draft layer aliases (one per draft layer).
pub(super) const DFLY_TARGET_LAYERS: [usize; DFLY_LAYERS] = [25, 29, 33, 37, 41];
pub(super) const DFLY_MASK_TOKEN_ID: i32 = 120_009;
pub(super) const DFLY_INTERMEDIATE: usize = 9216;
pub(super) const DFLY_LC_RANK: usize = 128;
pub(super) const DFLY_LC_INTER: usize = 3072;
pub(super) const DFLY_LC_SLOTS: usize = 7;
pub(super) const DFLY_CONF_IN: usize = 3200;
pub(super) const DFLY_MAX_STEPS: usize = 7;
pub(super) const DFLY_MAX_BATCH: usize = 2;
/// Logical scheduler state slots reported by Hy41FlashRank. With DFly MTP each round allocates
/// `k+1` candidate slots per active sequence plus one held decode-frontier slot; Hy4.1 has no
/// recurrent GDN state so this only sizes the scheduler's slot-ID pool (no VRAM cost).
#[inline]
pub(super) fn state_slot_count(max_batch: usize, dfly: bool) -> usize {
    if dfly {
        max_batch + 8 + DFLY_MAX_BATCH * (DFLY_MAX_STEPS + 1)
    } else {
        max_batch
    }
}

/// Draft block width (k) + 1 verify tokens per sequence.
pub(super) const DFLY_MAX_VERIFY: usize = DFLY_MAX_STEPS + 1;
/// Total verify rows for a full batch (both sequences).
pub(super) const DFLY_MAX_VERIFY_TOTAL: usize = DFLY_MAX_VERIFY * DFLY_MAX_BATCH;
/// Maximum union keys for draft attention: target top-2048 history + causal block.
pub(super) const DFLY_UNION_CAP: usize = HY41_INDEX_MAX_SEL + DFLY_MAX_STEPS;
/// Dense causal draft path is used while the anchor position is `<= index_topk` (the target
/// top-k at the source row then covers the full causal history).
pub(super) const DFLY_DENSE_LIMIT: i32 = HY41_INDEX_MAX_SEL as i32;
/// `sel_stride` of the draft reuse-index rows (union width, padded to 8).
pub(super) const DFLY_SEL_STRIDE: usize = DFLY_UNION_CAP + 1;
/// Sparse-verify union capacity: worst case T * max_sel = 8 * 2048 (the union of the
/// per-query selections at adjacent verify positions is typically ~2.1k keys).
pub(super) const DFLY_VERIFY_UNION_CAP: usize = DFLY_MAX_VERIFY * HY41_INDEX_MAX_SEL;
/// Minimum target sequence length for the union-compact verify path. Below this the prefill
/// gather-all + expand-all path is cheap enough and avoids the per-DSA-layer `union_count`
/// host sync; above it the union removes the O(seq_len) gather/expand term. The realistic
/// T=8 union is ~2.7k keys and the kernel+sync overhead is ~0.7ms/round, so the default
/// threshold is 8192; `ONECAT_DFLY_UNION_MIN_SEQ` overrides it for tuning/correctness tests
/// (set 2048 to force the union path at short context, `2147483647` to disable it).
pub(super) const DFLY_VERIFY_UNION_MIN_SEQ: i32 = 8192;

pub(super) fn dfly_verify_union_min_seq() -> i32 {
    std::env::var("ONECAT_DFLY_UNION_MIN_SEQ")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(DFLY_VERIFY_UNION_MIN_SEQ)
}

#[derive(Debug, Clone)]
pub(super) struct DflyDims {
    pub eps: f32,
    pub local_heads: usize,
    pub inter_local: usize,
    pub steps: usize,
}

impl DflyDims {
    pub(super) fn from_config(cfg: &ModelConfig, dims: &Hy41Dims, mtp_steps: usize) -> Result<Self> {
        let h = cfg
            .hy41
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFly requires ModelConfig.hy41"))?;
        let checks: [(&str, bool); 24] = [
            ("dfly_num_hidden_layers", h.dfly_num_layers == DFLY_LAYERS),
            (
                "dfly_target_kv_layers",
                h.dfly_target_kv_layers == DFLY_TARGET_LAYERS.to_vec(),
            ),
            (
                "dfly_target_index_layer",
                h.dfly_target_layers == DFLY_TARGET_LAYERS.to_vec(),
            ),
            ("dfly_block_size", h.dfly_block_size == 8),
            ("dfly_mask_token_id", h.dfly_mask_token_id == DFLY_MASK_TOKEN_ID),
            ("dfly_mlp_type", h.dfly_mlp_type == "dense"),
            ("dfly_intermediate_size", h.dfly_intermediate_size == DFLY_INTERMEDIATE),
            ("dfly_attn_causal", h.dfly_attn_causal),
            ("dfly_attn_post_proj_norm", h.dfly_attn_post_proj_norm),
            ("dfly_sample_from_anchor", h.dfly_sample_from_anchor),
            ("dfly_use_mtp_fuse012", h.dfly_use_mtp_fuse012),
            ("dfly_mtp_fusion", h.dfly_mtp_fusion == "fuse012"),
            ("dfly_enable_ihc", !h.dfly_enable_ihc),
            ("dfly_enable_hidden_correction", !h.dfly_enable_hidden_correction),
            ("dfly_enable_logit_correction", h.dfly_enable_logit_correction),
            ("dfly_logit_correction_rank", h.dfly_logit_correction_rank == DFLY_LC_RANK),
            ("dfly_logit_correction_num_slots", h.dfly_logit_correction_slots == DFLY_LC_SLOTS),
            ("dfly_enable_confidence_head", h.dfly_enable_confidence_head),
            ("dfly_has_own_lm_head", !h.dfly_has_own_lm_head),
            ("dfly_enable_lm_head_fp32", !h.dfly_enable_lm_head_fp32),
            ("dfly_target_index_topk", h.index_topk == HY41_INDEX_MAX_SEL),
            ("dfly_context_local_window", h.dfly_context_local_window.is_none()),
            ("dfly_rms_norm_eps", (h.rms_norm_eps - 1e-5).abs() < 1e-12),
            ("dfly_steps", (1..=DFLY_MAX_STEPS).contains(&mtp_steps)),
        ];
        for (name, ok) in checks {
            if !ok {
                bail!("Hy4.1 DFly2.1 requires {name} at the official Hy4.1-flash value");
            }
        }
        if h.dfly_logit_correction_rank != DFLY_LC_RANK
            || h.dfly_logit_correction_slots != DFLY_LC_SLOTS
        {
            bail!("Hy4.1 DFly2.1 requires logit correction rank=128 slots=7");
        }
        let local_heads = dims.local_dsa_heads;
        if local_heads == 0 || DFLY_INTERMEDIATE % super::types::HY41_REQUIRED_TP != 0 {
            bail!("DFly draft geometry invalid for TP4 (local_heads={local_heads})");
        }
        Ok(Self {
            eps: h.rms_norm_eps,
            local_heads,
            inter_local: DFLY_INTERMEDIATE / super::types::HY41_REQUIRED_TP,
            steps: mtp_steps,
        })
    }

    #[inline]
    fn q_heads_dim(&self) -> usize {
        self.local_heads * HY41_QK_HEAD
    }

    #[inline]
    fn kv_expand_local(&self) -> usize {
        self.local_heads * HY41_KV_EXPAND
    }
}

// ============================================================================
// Pure host helpers (unit-testable, no device dependencies)
// ============================================================================

/// IEEE-754 f32 -> f16 round-to-nearest-even (finite + inf; NaN maps to a quiet NaN).
pub(super) fn f32_to_f16(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let raw_exp = ((x >> 23) & 0xff) as u32;
    let mant = x & 0x007f_ffff;
    if raw_exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16).max(1);
    }
    let mut exp = raw_exp as i32 - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        let rounded = m + 0x0fff + ((m >> 13) & 1);
        return sign | (rounded >> 13) as u16;
    }
    let m = mant + 0x0fff + ((mant >> 13) & 1);
    let m = m >> 13;
    if m >= 0x400 {
        exp += 1;
        if exp >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((exp as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (m as u16)
}

/// fuse012 fusion on the draft block's first up-to-3 rows (in place):
/// `row0 += gate*fused`, `row1 += gate1*fused`, `row2 += gate2*fused`.
pub(super) fn fuse012_apply(
    blocks: &mut [f32],
    width: usize,
    hidden: usize,
    fused: &[f32],
    gate: &[f32],
    gate1: &[f32],
    gate2: &[f32],
) {
    debug_assert_eq!(fused.len(), hidden);
    let rows = width.min(3);
    let gates = [gate, gate1, gate2];
    for s in 0..rows {
        let row = &mut blocks[s * hidden..(s + 1) * hidden];
        for j in 0..hidden {
            row[j] += fused[j] * gates[s][j];
        }
    }
}

/// Draft/verify position vectors for a round at logical KV anchor `anchor` with a 1D M-RoPE
/// position delta `delta` (`rope_pos = logical + delta`, matching 1CatRT VLM decode steps).
/// Returns `(logical, rope)` vectors of length `k`: `logical` drives attention masks, DSA
/// selection causal counts and reuse-index history positions, while `rope` drives RoPE for
/// the newly written query / k_pe rows (VLM decode after an image prompt has `delta > 0`;
/// plain text has `delta == 0` so both vectors are identical).
pub(super) fn dfly_position_vectors(anchor: i32, delta: i32, k: usize) -> (Vec<i32>, Vec<i32>) {
    let logical = (0..k as i32).map(|i| anchor + i).collect();
    let rope = (0..k as i32).map(|i| anchor + delta + i).collect();
    (logical, rope)
}

/// Host-side build of the draft reuse indices for one draft layer.
///
/// * `anchor <= 2048`: dense causal over `0..anchor+k`, no `sel_idx` (mask_mode=0).
/// * `anchor > 2048`: history = target top-k snapshot entries `< anchor`; union =
///   history ++ `[anchor .. anchor+k)`; per query `q` the selected union indices are
///   `[0..history_len)` plus `[history_len .. history_len+q+1)`.
pub(super) struct ReusePlan {
    pub union_positions: Vec<i32>,
    pub sel_idx: Vec<i32>,
    pub sel_count: Vec<i32>,
    pub dense: bool,
    #[allow(dead_code)]
    pub history_len: usize,
}

pub(super) fn build_reuse_plan(
    anchor: i32,
    k: usize,
    snapshot: Option<&[i32]>,
) -> Result<ReusePlan> {
    if k == 0 || k > DFLY_MAX_STEPS {
        bail!("DFly draft width k={k} out of 1..={DFLY_MAX_STEPS}");
    }
    if anchor < 0 {
        bail!("DFly anchor {anchor} is negative");
    }
    if anchor <= DFLY_DENSE_LIMIT {
        let total = (anchor as usize) + k;
        if total > DFLY_UNION_CAP {
            bail!("DFly dense union {total} > capacity {DFLY_UNION_CAP}");
        }
        return Ok(ReusePlan {
            union_positions: (0..total as i32).collect(),
            sel_idx: Vec::new(),
            sel_count: Vec::new(),
            dense: true,
            history_len: total,
        });
    }
    let snap = snapshot.ok_or_else(|| anyhow::anyhow!("DFly reuse plan needs a top-k snapshot"))?;
    let mut history = Vec::with_capacity(HY41_INDEX_MAX_SEL);
    for &v in snap {
        if v >= 0 && v < anchor {
            history.push(v);
        }
    }
    let h = history.len();
    if h > HY41_INDEX_MAX_SEL {
        bail!("DFly history {h} > {HY41_INDEX_MAX_SEL}");
    }
    let mut union_positions = Vec::with_capacity(h + k);
    union_positions.extend_from_slice(&history);
    union_positions.extend(anchor..anchor + k as i32);
    let mut sel_idx = vec![-1i32; k * DFLY_SEL_STRIDE];
    let mut sel_count = vec![0i32; k];
    for q in 0..k {
        let cnt = h + q + 1;
        let row = &mut sel_idx[q * DFLY_SEL_STRIDE..(q + 1) * DFLY_SEL_STRIDE];
        for (i, slot) in row.iter_mut().take(h).enumerate() {
            *slot = i as i32;
        }
        for j in 0..=q {
            row[h + j] = (h + j) as i32;
        }
        sel_count[q] = cnt as i32;
    }
    Ok(ReusePlan {
        union_positions,
        sel_idx,
        sel_count,
        dense: false,
        history_len: h,
    })
}

/// Builds the 7 slot-scaled copies of `logit_correction.down_proj` (`W [128, 3072]` as F16
/// bits): `W_s = diag(slot_scale[s]) @ W` so `W_s @ x == slot_scale[s] * (W @ x)`.
pub(super) fn scale_down_proj_slots(
    down_f16_bits: &[u16],
    slot_scale: &[f32; DFLY_LC_SLOTS],
) -> Result<Vec<u16>> {
    let rows = DFLY_LC_RANK;
    let cols = DFLY_LC_INTER;
    if down_f16_bits.len() != rows * cols {
        bail!(
            "DFly down_proj has {} elements, expected {rows}*{cols}",
            down_f16_bits.len()
        );
    }
    let mut out = vec![0u16; DFLY_LC_SLOTS * rows * cols];
    for s in 0..DFLY_LC_SLOTS {
        let scale = slot_scale[s];
        let dst = &mut out[s * rows * cols..(s + 1) * rows * cols];
        for (d, &src) in dst.iter_mut().zip(down_f16_bits.iter()) {
            *d = f32_to_f16(f16_to_f32(src) * scale);
        }
    }
    Ok(out)
}

/// Confidence head: `sigmoid(proj.weight @ cat(hidden, lc_low) + bias)` with `weights` F32
/// `[1, 3200]`, `hidden` F32 `[3072]`, `lc_low` F32 `[128]` (scaled low from logit correction).
#[allow(dead_code)]
pub(super) fn confidence_score(
    weights: &[f32],
    bias: f32,
    hidden: &[f32],
    lc_low: &[f32],
) -> Result<f32> {
    let h = HY41_HIDDEN;
    let r = DFLY_LC_RANK;
    if weights.len() != DFLY_CONF_IN || hidden.len() != h || lc_low.len() != r {
        bail!(
            "DFly confidence head shapes: w={} hidden={} low={} (expected {DFLY_CONF_IN}/{h}/{r})",
            weights.len(),
            hidden.len(),
            lc_low.len()
        );
    }
    let mut dot = bias;
    for j in 0..h {
        dot += weights[j] * hidden[j];
    }
    for j in 0..r {
        dot += weights[h + j] * lc_low[j];
    }
    Ok(1.0 / (1.0 + (-dot).exp()))
}

// ============================================================================
// Weights
// ============================================================================

struct DflyLcWeights {
    hidden_norm: DevicePtr,
    embed_norm: DevicePtr,
    gate_proj: Hy41Linear,
    up_proj: Hy41Linear,
    /// 7 slot-scaled copies of `down_proj` `[128, 3072]`; slot `s` lives at pointer offset
    /// `s * 128 * 3072` elements in `down_slots_buf`.
    down_slots: Vec<Hy41Linear>,
    #[allow(dead_code)]
    down_slots_buf: DeviceBuffer,
    out_proj: Hy41Linear,
    #[allow(dead_code)]
    slot_scale: [f32; DFLY_LC_SLOTS],
    /// Host copies for the optional confidence head (input 3200 = hidden 3072 + low 128).
    #[allow(dead_code)]
    confidence_weight: Vec<f32>,
    #[allow(dead_code)]
    confidence_bias: f32,
}

struct DflyFusionWeights {
    #[allow(dead_code)]
    enorm: DevicePtr,
    #[allow(dead_code)]
    hnorm: DevicePtr,
    eh_proj: Hy41Linear,
    /// Raw (non-sigmoid) fuse012 gates, host F32 `[3072]`.
    gate: Vec<f32>,
    gate1: Vec<f32>,
    gate2: Vec<f32>,
}

pub(super) struct DflyLayerWeights {
    input_layernorm: DevicePtr,
    post_attention_layernorm: DevicePtr,
    attn: Hy41AttnWeights,
    mlp_gate: Hy41Linear,
    mlp_up: Hy41Linear,
    mlp_down: Hy41Linear,
}

pub(super) struct DflyWeights {
    layers: Vec<DflyLayerWeights>,
    final_norm: DevicePtr,
    fusion: DflyFusionWeights,
    lc: DflyLcWeights,
    #[allow(dead_code)]
    converted: Vec<DeviceBuffer>,
}

fn dfly_req<'a>(arena: &'a WeightArena, name: &str) -> Result<(&'a LoadedTensor, DevicePtr)> {
    let (meta, raw) = arena
        .get(name)
        .map_err(|e| anyhow::anyhow!("DFly missing tensor '{name}': {e}"))?;
    Ok((meta, DevicePtr::from_raw(raw)))
}

fn dfly_expect_shape(meta: &LoadedTensor, name: &str, shape: &[usize]) -> Result<()> {
    let got: Vec<i64> = meta.shape.clone();
    let want: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    if got != want {
        bail!("DFly tensor '{name}' expected shape {want:?}, got {got:?}");
    }
    Ok(())
}

fn dfly_fp16(arena: &WeightArena, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let (meta, ptr) = dfly_req(arena, name)?;
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!(
            "DFly tensor '{name}' expected dtype FP16, got {:?}",
            meta.dtype
        );
    }
    dfly_expect_shape(meta, name, shape)?;
    Ok(ptr)
}

fn dfly_lin(arena: &WeightArena, name: &str, n: usize, k: usize) -> Result<Hy41Linear> {
    let ptr = dfly_fp16(arena, name, &[n, k])?;
    Ok(Hy41Linear::new(
        LinearWeight::Fp16 {
            weight: ptr,
            n: n as i32,
            k: k as i32,
        },
        DevicePtr::null(),
    ))
}

fn dfly_read_f16_host(arena: &WeightArena, name: &str, count: usize, stream: OnecatStream) -> Result<Vec<f32>> {
    let (meta, ptr) = dfly_req(arena, name)?;
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!("DFly tensor '{name}' expected FP16 for host read, got {:?}", meta.dtype);
    }
    let n: usize = meta.shape.iter().map(|&d| d.max(0) as usize).product();
    if n != count {
        bail!("DFly tensor '{name}' expected {count} elements, got shape {:?}", meta.shape);
    }
    let bits: Vec<u16> = read_device_vec(ptr, count, stream)?;
    Ok(bits.into_iter().map(f16_to_f32).collect())
}

fn bind_dfly_weights(
    sess: &Session,
    arena: &WeightArena,
    dims: &Hy41Dims,
    dfly_dims: &DflyDims,
    rank: usize,
    stream: OnecatStream,
) -> Result<DflyWeights> {
    let hidden = HY41_HIDDEN;
    let local_heads = dfly_dims.local_heads;
    let inter_local = dfly_dims.inter_local;
    let q_heads_dim = dfly_dims.q_heads_dim();
    let kv_expand_local = dfly_dims.kv_expand_local();
    let converted: Vec<DeviceBuffer> = Vec::new();
    let mut layers = Vec::with_capacity(DFLY_LAYERS);
    for li in 0..DFLY_LAYERS {
        let p = format!("model.dfly_layers.{li}");
        let ap = format!("{p}.self_attn");
        let q_a_proj = dfly_lin(arena, &format!("{ap}.q_a_proj.weight"), HY41_Q_LORA, hidden)?;
        let q_b_proj = dfly_lin(arena, &format!("{ap}.q_b_proj.weight"), q_heads_dim, HY41_Q_LORA)?;
        let (kv_a_meta, kv_a_base) = dfly_req(arena, &format!("{ap}.kv_a_proj_with_mqa.weight"))?;
        if kv_a_meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
            bail!("DFly '{ap}.kv_a_proj_with_mqa.weight' expected FP16");
        }
        dfly_expect_shape(kv_a_meta, &format!("{ap}.kv_a_proj_with_mqa.weight"), &[HY41_KV_LATENT, hidden])?;
        let kv_cmpr_proj = Hy41Linear::new(
            LinearWeight::Fp16 {
                weight: kv_a_base,
                n: HY41_KV_LORA as i32,
                k: hidden as i32,
            },
            DevicePtr::null(),
        );
        let k_pe_proj = Hy41Linear::new(
            LinearWeight::Fp16 {
                weight: kv_a_base.elem_add::<u16>(HY41_KV_LORA * hidden),
                n: HY41_QK_ROPE as i32,
                k: hidden as i32,
            },
            DevicePtr::null(),
        );
        let kv_b_proj = dfly_lin(
            arena,
            &format!("{ap}.kv_b_proj.weight"),
            kv_expand_local,
            HY41_KV_LORA,
        )?;
        let o_proj = dfly_lin(arena, &format!("{ap}.o_proj.weight"), hidden, q_heads_dim)?;
        let linear_gate = dfly_lin(arena, &format!("{ap}.linear_gate.weight"), q_heads_dim, hidden)?;
        let q_a_layernorm = dfly_fp16(arena, &format!("{ap}.q_a_layernorm.weight"), &[HY41_Q_LORA])?;
        let kv_a_layernorm = dfly_fp16(arena, &format!("{ap}.kv_a_layernorm.weight"), &[HY41_KV_LORA])?;
        let post_proj_norm = dfly_fp16(arena, &format!("{ap}.post_proj_norm.weight"), &[hidden])?;
        let (sink_meta, sink_base) = dfly_req(arena, &format!("{ap}.learnable_sink_param"))?;
        if sink_meta.dtype != OnecatDtype::ONECAT_DTYPE_FP32 {
            bail!("DFly '{ap}.learnable_sink_param' expected FP32 (packer converts BF16->F32)");
        }
        dfly_expect_shape(sink_meta, &format!("{ap}.learnable_sink_param"), &[32])?;
        let sink = sink_base.byte_add(rank * local_heads * 4);
        let input_layernorm = dfly_fp16(arena, &format!("{p}.input_layernorm.weight"), &[hidden])?;
        let post_attention_layernorm =
            dfly_fp16(arena, &format!("{p}.post_attention_layernorm.weight"), &[hidden])?;
        let mlp_gate = dfly_lin(arena, &format!("{p}.mlp.gate_proj.weight"), inter_local, hidden)?;
        let mlp_up = dfly_lin(arena, &format!("{p}.mlp.up_proj.weight"), inter_local, hidden)?;
        let mlp_down = dfly_lin(arena, &format!("{p}.mlp.down_proj.weight"), hidden, inter_local)?;
        layers.push(DflyLayerWeights {
            input_layernorm,
            post_attention_layernorm,
            attn: Hy41AttnWeights {
                q_a_proj,
                q_b_proj,
                kv_cmpr_proj,
                k_pe_proj,
                kv_b_proj,
                o_proj,
                linear_gate,
                q_a_layernorm,
                kv_a_layernorm,
                post_proj_norm,
                sink,
            },
            mlp_gate,
            mlp_up,
            mlp_down,
        });
    }
    let final_norm = dfly_fp16(arena, "model.dfly_layers.final_norm.weight", &[hidden])?;

    // mtp_fusion: fuse012 gates are raw non-sigmoid BF16 vectors; read to host once.
    let mf = "model.dfly_layers.mtp_fusion";
    let enorm = dfly_fp16(arena, &format!("{mf}.enorm.weight"), &[hidden])?;
    let hnorm = dfly_fp16(arena, &format!("{mf}.hnorm.weight"), &[hidden])?;
    let eh_proj = dfly_lin(arena, &format!("{mf}.eh_proj.weight"), hidden, 2 * hidden)?;
    let gate = dfly_read_f16_host(arena, &format!("{mf}.gate"), hidden, stream)?;
    let gate1 = dfly_read_f16_host(arena, &format!("{mf}.gate1"), hidden, stream)?;
    let gate2 = dfly_read_f16_host(arena, &format!("{mf}.gate2"), hidden, stream)?;

    // logit correction: slot_scale is F32; fold it into 7 copies of down_proj.
    let lp = "model.dfly_layers.logit_correction";
    let hidden_norm = dfly_fp16(arena, &format!("{lp}.hidden_norm.weight"), &[hidden])?;
    let embed_norm = dfly_fp16(arena, &format!("{lp}.embed_norm.weight"), &[hidden])?;
    let gate_proj = dfly_lin(arena, &format!("{lp}.gate_proj.weight"), DFLY_LC_INTER, 2 * hidden)?;
    let up_proj = dfly_lin(arena, &format!("{lp}.up_proj.weight"), DFLY_LC_INTER, 2 * hidden)?;
    let out_proj = dfly_lin(arena, &format!("{lp}.out_proj.weight"), HY41_VOCAB, DFLY_LC_RANK)?;
    let (down_meta, down_ptr) = dfly_req(arena, &format!("{lp}.down_proj.weight"))?;
    if down_meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!("DFly '{lp}.down_proj.weight' expected FP16");
    }
    dfly_expect_shape(down_meta, &format!("{lp}.down_proj.weight"), &[DFLY_LC_RANK, DFLY_LC_INTER])?;
    let down_bits: Vec<u16> = read_device_vec(down_ptr, DFLY_LC_RANK * DFLY_LC_INTER, stream)?;
    let (scale_meta, scale_ptr) = dfly_req(arena, &format!("{lp}.slot_scale"))?;
    if scale_meta.dtype != OnecatDtype::ONECAT_DTYPE_FP32 {
        bail!("DFly '{lp}.slot_scale' expected FP32 (packer converts BF16->F32)");
    }
    dfly_expect_shape(scale_meta, &format!("{lp}.slot_scale"), &[DFLY_LC_SLOTS])?;
    let scale_vec: Vec<f32> = read_device_vec(scale_ptr, DFLY_LC_SLOTS, stream)?;
    let mut slot_scale = [0f32; DFLY_LC_SLOTS];
    slot_scale.copy_from_slice(&scale_vec);
    let scaled_down = scale_down_proj_slots(&down_bits, &slot_scale)?;
    let down_slots_buf = alloc_copy(sess, &scaled_down, stream)?;
    let mut down_slots = Vec::with_capacity(DFLY_LC_SLOTS);
    for s in 0..DFLY_LC_SLOTS {
        let ptr = DevicePtr::from_buf(&down_slots_buf).elem_add::<u16>(s * DFLY_LC_RANK * DFLY_LC_INTER);
        down_slots.push(Hy41Linear::new(
            LinearWeight::Fp16 {
                weight: ptr,
                n: DFLY_LC_RANK as i32,
                k: DFLY_LC_INTER as i32,
            },
            DevicePtr::null(),
        ));
    }

    // Confidence head (optional at runtime; host weights for parity/unit checks).
    let confidence_weight =
        dfly_read_f16_host(arena, "model.dfly_layers.confidence_head.proj.weight", DFLY_CONF_IN, stream)?;
    let confidence_bias = dfly_read_f16_host(arena, "model.dfly_layers.confidence_head.proj.bias", 1, stream)?
        .first()
        .copied()
        .unwrap_or(0.0);
    let _ = dims;
    Ok(DflyWeights {
        layers,
        final_norm,
        fusion: DflyFusionWeights {
            enorm,
            hnorm,
            eh_proj,
            gate,
            gate1,
            gate2,
        },
        lc: DflyLcWeights {
            hidden_norm,
            embed_norm,
            gate_proj,
            up_proj,
            down_slots,
            down_slots_buf,
            out_proj,
            slot_scale,
            confidence_weight,
            confidence_bias,
        },
        converted,
    })
}

fn alloc_copy<T: Copy>(sess: &Session, src: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_zeroed(std::mem::size_of_val(src).max(16), stream)?;
    buf.copy_from_host_slice(src, stream)?;
    Ok(buf)
}

// ============================================================================
// Buffers & host state
// ============================================================================

/// Upper bound on the dedicated DFly scratch bytes allocated before the target KV cache is
/// sized (`Hy41Buffers::alloc` reserves these so KV capacity reflects the drafter).
pub(super) fn scratch_bytes() -> u64 {
    let f16 = |n: usize| (n * 2 + 64) as u64;
    let i32b = |n: usize| (n * 4 + 64) as u64;
    let v = HY41_VOCAB;
    f16(DFLY_MAX_STEPS * HY41_HIDDEN) // blocks
        + 6 * f16(DFLY_MAX_VERIFY * HY41_HIDDEN) // h, res, mlp, final_h, normed, pre
        + f16(DFLY_MAX_VERIFY * HY41_Q_LORA) // qr_norm
        + 3 * f16(HY41_HIDDEN) // fuse_e, fuse_h, fuse_out
        + f16(2 * HY41_HIDDEN) // fuse_cat
        + 5 * i32b(DFLY_MAX_VERIFY) // draft_in_ids, draft_pos, draft_rope_pos, draft_ids, draft_slots
        + i32b(DFLY_UNION_CAP) // union_pos
        + i32b(DFLY_MAX_VERIFY * DFLY_SEL_STRIDE) // sel_idx
        + i32b(DFLY_MAX_VERIFY) // sel_count
        + f16(DFLY_MAX_STEPS * v) // logits_base
        + 2 * f16(v) // delta, corr
        + 3 * f16(HY41_HIDDEN) // lc_en, lc_h, embed_prev
        + 2 * f16(2 * HY41_HIDDEN) // lc_cat, lc_gu
        + f16(DFLY_LC_RANK) // lc_low
        + f16(DFLY_MAX_BATCH * HY41_HIDDEN) // h_prev
        + i32b(DFLY_MAX_BATCH * DFLY_LAYERS * HY41_INDEX_MAX_SEL) // topk_prev
        + i32b(DFLY_LAYERS * DFLY_MAX_VERIFY_TOTAL * HY41_INDEX_MAX_SEL) // topk_rows
        + f16(DFLY_MAX_VERIFY_TOTAL * HY41_HIDDEN) // h_rows
        + f16(DFLY_MAX_BATCH * HY41_DSA_LAYERS.len() * DFLY_MAX_VERIFY * HY41_INDEX_HEAD_DIM) // ik_rows
        + f16(DFLY_MAX_BATCH * HY41_DSA_LAYERS.len() * HY41_INDEX_KPOOL * HY41_INDEX_HEAD_DIM) // pre_tail
        + i32b(DFLY_MAX_VERIFY_TOTAL) // verify_ids
        + i32b(DFLY_VERIFY_UNION_CAP) // verify_union_pos
        + i32b(DFLY_MAX_VERIFY * HY41_INDEX_MAX_SEL) // verify_union_row_idx
        + i32b(1) // verify_union_count
        + 4096 // slack
}

pub(super) struct DflyBuffers {
    blocks: DeviceBuffer,
    /// Target verify hidden for the current round (`d_hidden` capture row).
    h: DeviceBuffer,
    /// Draft layer residual stream (`pre` = hidden at layer input, `res` = post-attention residual).
    pre: DeviceBuffer,
    res: DeviceBuffer,
    mlp: DeviceBuffer,
    final_h: DeviceBuffer,
    normed: DeviceBuffer,
    qr_norm: DeviceBuffer,
    fuse_e: DeviceBuffer,
    fuse_h: DeviceBuffer,
    fuse_cat: DeviceBuffer,
    fuse_out: DeviceBuffer,
    draft_in_ids: DeviceBuffer,
    /// Logical positions of the draft block (`anchor + i`): attention masks / selection order.
    draft_pos: DeviceBuffer,
    /// RoPE positions of the draft block (`anchor + delta + i`): query and new k_pe rope.
    draft_rope_pos: DeviceBuffer,
    draft_ids: DeviceBuffer,
    draft_slots: DeviceBuffer,
    union_pos: DeviceBuffer,
    sel_idx: DeviceBuffer,
    sel_count: DeviceBuffer,
    logits_base: DeviceBuffer,
    delta: DeviceBuffer,
    corr: DeviceBuffer,
    lc_en: DeviceBuffer,
    lc_cat: DeviceBuffer,
    lc_gu: DeviceBuffer,
    lc_h: DeviceBuffer,
    lc_low: DeviceBuffer,
    embed_prev: DeviceBuffer,
    h_prev: DeviceBuffer,
    topk_prev: DeviceBuffer,
    topk_rows: DeviceBuffer,
    h_rows: DeviceBuffer,
    ik_rows: DeviceBuffer,
    pre_tail: DeviceBuffer,
    verify_ids: DeviceBuffer,
    /// Union-compact long-context verify (mask_mode=2 over `verify_union_pos`).
    verify_union_pos: DeviceBuffer,
    verify_union_row_idx: DeviceBuffer,
    verify_union_count: DeviceBuffer,
}

fn dalloc(sess: &Session, bytes: usize, stream: OnecatStream) -> Result<DeviceBuffer> {
    Ok(sess.alloc_zeroed(bytes.max(16), stream)?)
}

impl DflyBuffers {
    fn alloc(sess: &Session, stream: OnecatStream) -> Result<Self> {
        let h = HY41_HIDDEN;
        let v = HY41_VOCAB;
        let f2 = |n: usize| n * 2;
        let f4 = |n: usize| n * 4;
        Ok(Self {
            blocks: dalloc(sess, f2(DFLY_MAX_STEPS * h), stream)?,
            h: dalloc(sess, f2(DFLY_MAX_VERIFY * h), stream)?,
            pre: dalloc(sess, f2(DFLY_MAX_VERIFY * h), stream)?,
            res: dalloc(sess, f2(DFLY_MAX_VERIFY * h), stream)?,
            mlp: dalloc(sess, f2(DFLY_MAX_VERIFY * h), stream)?,
            final_h: dalloc(sess, f2(DFLY_MAX_VERIFY * h), stream)?,
            normed: dalloc(sess, f2(DFLY_MAX_VERIFY * h), stream)?,
            qr_norm: dalloc(sess, f2(DFLY_MAX_VERIFY * HY41_Q_LORA), stream)?,
            fuse_e: dalloc(sess, f2(h), stream)?,
            fuse_h: dalloc(sess, f2(h), stream)?,
            fuse_cat: dalloc(sess, f2(2 * h), stream)?,
            fuse_out: dalloc(sess, f2(h), stream)?,
            draft_in_ids: dalloc(sess, f4(DFLY_MAX_VERIFY), stream)?,
            draft_pos: dalloc(sess, f4(DFLY_MAX_VERIFY), stream)?,
            draft_rope_pos: dalloc(sess, f4(DFLY_MAX_VERIFY), stream)?,
            draft_ids: dalloc(sess, f4(DFLY_MAX_VERIFY), stream)?,
            draft_slots: dalloc(sess, f4(DFLY_MAX_VERIFY), stream)?,
            union_pos: dalloc(sess, f4(DFLY_UNION_CAP), stream)?,
            sel_idx: dalloc(sess, f4(DFLY_MAX_VERIFY * DFLY_SEL_STRIDE), stream)?,
            sel_count: dalloc(sess, f4(DFLY_MAX_VERIFY), stream)?,
            logits_base: dalloc(sess, f2(DFLY_MAX_STEPS * v), stream)?,
            delta: dalloc(sess, f2(v), stream)?,
            corr: dalloc(sess, f2(v), stream)?,
            lc_en: dalloc(sess, f2(h), stream)?,
            lc_cat: dalloc(sess, f2(2 * h), stream)?,
            lc_gu: dalloc(sess, f2(2 * HY41_HIDDEN), stream)?,
            lc_h: dalloc(sess, f2(HY41_HIDDEN), stream)?,
            lc_low: dalloc(sess, f2(DFLY_LC_RANK), stream)?,
            embed_prev: dalloc(sess, f2(h), stream)?,
            h_prev: dalloc(sess, f2(DFLY_MAX_BATCH * h), stream)?,
            topk_prev: dalloc(
                sess,
                f4(DFLY_MAX_BATCH * DFLY_LAYERS * HY41_INDEX_MAX_SEL),
                stream,
            )?,
            topk_rows: dalloc(
                sess,
                f4(DFLY_LAYERS * DFLY_MAX_VERIFY_TOTAL * HY41_INDEX_MAX_SEL),
                stream,
            )?,
            h_rows: dalloc(sess, f2(DFLY_MAX_VERIFY_TOTAL * h), stream)?,
            ik_rows: dalloc(
                sess,
                f2(DFLY_MAX_BATCH
                    * HY41_DSA_LAYERS.len()
                    * DFLY_MAX_VERIFY
                    * HY41_INDEX_HEAD_DIM),
                stream,
            )?,
            pre_tail: dalloc(
                sess,
                f2(DFLY_MAX_BATCH
                    * HY41_DSA_LAYERS.len()
                    * HY41_INDEX_KPOOL
                    * HY41_INDEX_HEAD_DIM),
                stream,
            )?,
            verify_ids: dalloc(sess, f4(DFLY_MAX_VERIFY_TOTAL), stream)?,
            verify_union_pos: dalloc(sess, f4(DFLY_VERIFY_UNION_CAP), stream)?,
            verify_union_row_idx: dalloc(
                sess,
                f4(DFLY_MAX_VERIFY * HY41_INDEX_MAX_SEL),
                stream,
            )?,
            verify_union_count: dalloc(sess, f4(1), stream)?,
        })
    }
}

/// Per-sequence state for one target verify forward.
#[derive(Debug, Clone)]
pub(super) struct VerifySeqPending {
    /// Anchor/bonus input token (verify row 0, committed at position `base_kv_len`).
    pub(super) bonus: i32,
    pub(super) pre_indexer: Option<super::types::IndexerState>,
    /// IndexPool bank used by the verify forward for this sequence.
    pub(super) pre_bank: Option<usize>,
    /// Committed input state slot used by the verify forward (Engram history key).
    pub(super) engram_slot: i32,
    /// Candidate output state slots `[k+1]`; after acceptance `j`, slot `j` becomes the
    /// sequence's committed slot for the next round.
    pub(super) out_slots: Vec<i32>,
    pub(super) pre_engram: [i32; 3],
    /// 1D M-RoPE position delta used by the verify forward (0 for text-only); needed by the
    /// IndexPool rollback to re-apply the MRoPE pooled-key fix with the same delta.
    pub(super) pool_delta: i32,
    pub(super) topk_layers_captured: u8,
    pub(super) ik_layers_captured: u16,
    pub(super) pre_tail_layers_captured: u16,
}

/// Per-forward capture request (set by `execute_dfly_round` before the target verify pass, or
/// implicitly from `logit_token_indices` during prefill steps).
#[derive(Debug, Clone)]
pub(super) struct VerifyPending {
    pub(super) k: usize,
    pub(super) num_verify: usize,
    pub(super) batch: usize,
    pub(super) seqs: Vec<VerifySeqPending>,
}

#[derive(Debug, Default)]
pub(super) struct DflyHost {
    /// Step-token row indices captured from `d_hidden` / `d_idx_sel`.
    pub(super) capture_rows: Vec<i32>,
    /// Owning step sequence index for each capture row.
    pub(super) capture_seq_idx: Vec<usize>,
    /// Stable MTP batch slot for each capture row (non-verify forwards; -1 = skip saving).
    pub(super) capture_slots: Vec<i32>,
    /// Per-step-sequence bitmask of target index layers whose top-k row was captured.
    pub(super) capture_topk_layers: Cell<[u8; DFLY_MAX_BATCH]>,
    /// Per-verify-sequence masks for IndexPool rollback capture.
    pub(super) ik_layers_captured: Cell<[u16; DFLY_MAX_BATCH]>,
    pub(super) pre_tail_layers_captured: Cell<[u16; DFLY_MAX_BATCH]>,
    /// `Some` while a target verify forward is in flight / awaiting `execute_mtp_sync`.
    pub(super) verify_pending: Option<VerifyPending>,
    /// Last prefill/target forward capture summary (legacy observability fields).
    pub(super) topk_layers_last: u8,
    pub(super) ik_layers_last: u16,
    pub(super) pre_tail_layers_last: u16,
    /// Per-MTP-slot bitmask of target index layers available in `topk_prev` (0x1f = all 5).
    pub(super) topk_prev_layers: [u8; DFLY_MAX_BATCH],
}

pub(crate) struct DflyState {
    pub(super) dims: DflyDims,
    pub(super) weights: DflyWeights,
    pub(super) bufs: DflyBuffers,
    pub(super) host: DflyHost,
    /// Optional zero-extra-sync CUDA-event stage timer (`--spec-gpu-timing`).
    pub(super) spec_timer: crate::blocks::SpecGpuTimer,
}

impl DflyState {
    pub(super) fn steps(&self) -> usize {
        self.dims.steps
    }
}

/// Builds the DFly drafter state (weights + buffers) for a rank when `--mtp-steps > 0`.
pub(super) fn init_dfly(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    dims: &Hy41Dims,
    rank: usize,
    mtp_steps: usize,
    stream: OnecatStream,
) -> Result<DflyState> {
    let dfly_dims = DflyDims::from_config(model_cfg, dims, mtp_steps)?;
    if !arena_has_dfly(arena) {
        bail!(
            "DFly requested (--mtp-steps {mtp_steps}) but the pack has no model.dfly_layers.* tensors; \
             build the pack with `onecat pack --include-dfly`"
        );
    }
    let weights = bind_dfly_weights(sess, arena, dims, &dfly_dims, rank, stream)?;
    let bufs = DflyBuffers::alloc(sess, stream)?;
    stream_sync(stream)?;
    Ok(DflyState {
        dims: dfly_dims,
        weights,
        bufs,
        host: DflyHost::default(),
        spec_timer: crate::blocks::SpecGpuTimer::default(),
    })
}

fn arena_has_dfly(arena: &WeightArena) -> bool {
    arena.get("model.dfly_layers.final_norm.weight").is_ok()
}

// ============================================================================
// Rank hooks (called from forward.rs / attention.rs / indexer.rs)
// ============================================================================

impl super::Hy41FlashRank {
    /// Drops any stale in-flight DFly verify state (called by `prepare_step`).
    #[inline]
    pub(super) fn dfly_clear_pending(&mut self) {
        if let Some(d) = self.dfly.as_mut() {
            d.host.verify_pending = None;
        }
    }

    /// Sets up per-forward capture rows. Called at the start of `forward_impl`.
    pub(super) fn dfly_begin_forward(
        &mut self,
        logit_token_indices: Option<&[i32]>,
        num_tokens: usize,
        mtp_seq_slots: &[i32],
    ) -> Result<()> {
        let Some(d) = self.dfly.as_mut() else {
            return Ok(());
        };
        let verify = d
            .host
            .verify_pending
            .as_ref()
            .map(|v| (v.batch, v.num_verify));
        let mut rows: Vec<i32> = Vec::new();
        let mut seq_idx: Vec<usize> = Vec::new();
        let mut slots: Vec<i32> = Vec::new();
        if let Some((batch, nv)) = verify {
            let total = batch * nv;
            if total > num_tokens || total > DFLY_MAX_VERIFY_TOTAL {
                bail!(
                    "DFly verify rows {total} exceed tokens {num_tokens}/cap {DFLY_MAX_VERIFY_TOTAL}"
                );
            }
            rows.extend(0..total as i32);
            seq_idx.extend((0..total).map(|r| r / nv.max(1)));
            slots.resize(total, -1);
        } else if !mtp_seq_slots.is_empty() {
            // Multi-sequence steps: capture one final-token row per MTP-eligible sequence.
            let empty_logits = logit_token_indices.is_some_and(|idx| idx.is_empty());
            if !empty_logits {
                for (s, &slot) in mtp_seq_slots.iter().enumerate() {
                    if slot < 0 {
                        continue;
                    }
                    if slot as usize >= DFLY_MAX_BATCH {
                        bail!(
                            "DFly mtp_seq_slot {slot} >= max batch {DFLY_MAX_BATCH} (seq {s})"
                        );
                    }
                    let row = match logit_token_indices {
                        Some(idx) => idx.get(s).copied().ok_or_else(|| {
                            anyhow::anyhow!(
                                "DFly capture: logit_token_indices len {} < MTP seq {s}",
                                idx.len()
                            )
                        })?,
                        None if num_tokens == mtp_seq_slots.len() => s as i32,
                        None => {
                            bail!(
                                "DFly capture: one token per sequence expected for decode capture"
                            );
                        }
                    };
                    rows.push(row);
                    seq_idx.push(s);
                    slots.push(slot);
                }
            }
        } else {
            // Legacy/manual single-sequence path (no MTP slot metadata).
            let legacy_rows = match logit_token_indices {
                Some(idx) => idx.to_vec(),
                None if num_tokens == 1 => vec![0],
                None => (0..num_tokens as i32).collect(),
            };
            if legacy_rows.len() == 1 {
                rows.push(legacy_rows[0]);
                seq_idx.push(0);
                slots.push(0);
            }
        }
        if rows.len() > DFLY_MAX_VERIFY_TOTAL {
            bail!(
                "DFly capture rows {} exceed capacity {DFLY_MAX_VERIFY_TOTAL}",
                rows.len()
            );
        }
        for &r in &rows {
            if r < 0 || r as usize >= num_tokens {
                bail!("DFly capture row {r} out of 0..{num_tokens}");
            }
        }
        d.host.capture_rows = rows;
        d.host.capture_seq_idx = seq_idx;
        d.host.capture_slots = slots;
        d.host
            .capture_topk_layers
            .set([0u8; DFLY_MAX_BATCH]);
        d.host
            .ik_layers_captured
            .set([0u16; DFLY_MAX_BATCH]);
        d.host
            .pre_tail_layers_captured
            .set([0u16; DFLY_MAX_BATCH]);
        Ok(())
    }

    pub(super) fn dfly_capture_hidden(&self, stream: OnecatStream) -> Result<()> {
        let Some(d) = self.dfly.as_ref() else {
            return Ok(());
        };
        if d.host.capture_rows.is_empty() {
            return Ok(());
        }
        let row_bytes = HY41_HIDDEN * 2;
        let rows = &d.host.capture_rows;
        // Verify rows (and single-row prefill captures) are contiguous: one bulk D2D copy.
        let contiguous = rows.windows(2).all(|w| w[1] == w[0] + 1);
        if contiguous {
            let src = DevicePtr::from_buf_offset(&self.bufs.d_hidden, rows[0] as usize * row_bytes);
            let dst = DeviceMutPtr::from_buf_offset(&d.bufs.h_rows, 0);
            memcpy_d2d_async(dst, src, rows.len() * row_bytes, stream)?;
            return Ok(());
        }
        for (cap_idx, &row) in rows.iter().enumerate() {
            let src = DevicePtr::from_buf_offset(&self.bufs.d_hidden, row as usize * row_bytes);
            let dst = DeviceMutPtr::from_buf_offset(&d.bufs.h_rows, cap_idx * row_bytes);
            memcpy_d2d_async(dst, src, row_bytes, stream)?;
        }
        Ok(())
    }

    /// Publishes the capture counters after a forward completes and, for non-verify forwards,
    /// saves every captured MTP-eligible sequence's hidden + top-k snapshot into its draft slot.
    pub(super) fn dfly_after_forward(&mut self, stream: OnecatStream) -> Result<()> {
        let Some(d) = self.dfly.as_mut() else {
            return Ok(());
        };
        let topk_hit = d.host.capture_topk_layers.get();
        let ik_hit = d.host.ik_layers_captured.get();
        let pre_hit = d.host.pre_tail_layers_captured.get();
        d.host.topk_layers_last = topk_hit[0];
        d.host.ik_layers_last = ik_hit[0];
        d.host.pre_tail_layers_last = pre_hit[0];
        if let Some(v) = d.host.verify_pending.as_mut() {
            for b in 0..v.batch.min(DFLY_MAX_BATCH) {
                v.seqs[b].topk_layers_captured = topk_hit[b];
                v.seqs[b].ik_layers_captured = ik_hit[b];
                v.seqs[b].pre_tail_layers_captured = pre_hit[b];
            }
            return Ok(());
        }
        if d.host.capture_rows.is_empty() {
            return Ok(());
        }
        let h_row_bytes = HY41_HIDDEN * 2;
        let idx_row_bytes = HY41_INDEX_MAX_SEL * 4;
        for cap_idx in 0..d.host.capture_rows.len() {
            let slot = d.host.capture_slots.get(cap_idx).copied().unwrap_or(-1);
            if slot < 0 || slot as usize >= DFLY_MAX_BATCH {
                continue;
            }
            let slot = slot as usize;
            let owner = d.host.capture_seq_idx.get(cap_idx).copied().unwrap_or(0);
            let src = DevicePtr::from_buf_offset(&d.bufs.h_rows, cap_idx * h_row_bytes);
            let dst = DeviceMutPtr::from_buf_offset(&d.bufs.h_prev, slot * h_row_bytes);
            memcpy_d2d_async(dst, src, h_row_bytes, stream)?;
            let mask = topk_hit.get(owner).copied().unwrap_or(0);
            if mask == 0x1f {
                for layer in 0..DFLY_LAYERS {
                    let src = DevicePtr::from_buf_offset(
                        &d.bufs.topk_rows,
                        (layer * DFLY_MAX_VERIFY_TOTAL + cap_idx) * idx_row_bytes,
                    );
                    let dst = DeviceMutPtr::from_buf_offset(
                        &d.bufs.topk_prev,
                        (slot * DFLY_LAYERS + layer) * idx_row_bytes,
                    );
                    memcpy_d2d_async(dst, src, idx_row_bytes, stream)?;
                }
                d.host.topk_prev_layers[slot] = 0x1f;
            } else {
                d.host.topk_prev_layers[slot] = 0;
            }
        }
        Ok(())
    }

    /// Copies the selected target IndexPool rows (`d_idx_sel[cap_row]`) for a target index layer
    /// into `d_dfly_topk_rows[layer_slot][cap_idx]` right after `indexer_select`.
    /// `selected_seq_mask` marks the step sequences that ran the IndexPool sparse path.
    pub(super) fn dfly_capture_topk(
        &self,
        il: usize,
        num_tokens: usize,
        selected_seq_mask: u32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(layer_slot) = DFLY_TARGET_LAYERS.iter().position(|&l| l == il) else {
            return Ok(());
        };
        let Some(d) = self.dfly.as_ref() else {
            return Ok(());
        };
        if d.host.capture_rows.is_empty() {
            return Ok(());
        }
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFly top-k capture requires IndexPool buffers"))?;
        let row_bytes = HY41_INDEX_MAX_SEL * 4;
        let rows = &d.host.capture_rows;
        for &row in rows {
            if row < 0 || row as usize >= num_tokens {
                bail!("DFly top-k capture row {row} out of 0..{num_tokens} (layer {il})");
            }
        }
        let owners = &d.host.capture_seq_idx;
        let selected: Vec<bool> = (0..rows.len())
            .map(|i| {
                let owner = owners.get(i).copied().unwrap_or(0);
                selected_seq_mask & (1u32 << owner.min(31)) != 0
            })
            .collect();
        let all_selected = selected.iter().all(|&s| s);
        let contiguous = rows.windows(2).all(|w| w[1] == w[0] + 1);
        let dst_base = layer_slot * DFLY_MAX_VERIFY_TOTAL * row_bytes;
        let mut copied_owners: Vec<usize> = Vec::new();
        if all_selected && contiguous {
            let src = DevicePtr::from_buf_offset(&ib.d_idx_sel, rows[0] as usize * row_bytes);
            let dst = DeviceMutPtr::from_buf_offset(&d.bufs.topk_rows, dst_base);
            memcpy_d2d_async(dst, src, rows.len() * row_bytes, stream)?;
            for i in 0..rows.len() {
                let owner = owners.get(i).copied().unwrap_or(0);
                if !copied_owners.contains(&owner) {
                    copied_owners.push(owner);
                }
            }
        } else {
            for (cap_idx, &row) in rows.iter().enumerate() {
                if !selected[cap_idx] {
                    continue;
                }
                let src = DevicePtr::from_buf_offset(&ib.d_idx_sel, row as usize * row_bytes);
                let dst = DeviceMutPtr::from_buf_offset(
                    &d.bufs.topk_rows,
                    dst_base + cap_idx * row_bytes,
                );
                memcpy_d2d_async(dst, src, row_bytes, stream)?;
                let owner = owners.get(cap_idx).copied().unwrap_or(0);
                if !copied_owners.contains(&owner) {
                    copied_owners.push(owner);
                }
            }
        }
        if !copied_owners.is_empty() {
            let mut masks = d.host.capture_topk_layers.get();
            for owner in copied_owners {
                if owner < DFLY_MAX_BATCH {
                    masks[owner] |= 1u8 << layer_slot;
                }
            }
            d.host.capture_topk_layers.set(masks);
        }
        Ok(())
    }

    /// Saves the pre-chunk tail `ik` rows of one verify sequence for a DSA layer.
    pub(super) fn dfly_capture_pool_pre(
        &self,
        il: usize,
        bank: usize,
        seq_idx: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(slot) = HY41_DSA_LAYERS.iter().position(|&l| l == il) else {
            return Ok(());
        };
        let Some(d) = self.dfly.as_ref() else {
            return Ok(());
        };
        if d.host.verify_pending.is_none() {
            return Ok(());
        }
        if seq_idx >= DFLY_MAX_BATCH {
            bail!("DFly verify pre-tail capture seq {seq_idx} >= batch {DFLY_MAX_BATCH}");
        }
        let Some(ib) = self.bufs.indexer.as_ref() else {
            return Ok(());
        };
        let bytes = HY41_INDEX_KPOOL * HY41_INDEX_HEAD_DIM * 2;
        let src = DevicePtr::from_buf_offset(
            &ib.d_idx_tail_ik,
            ib.tail_layer_offset_bytes(bank, slot),
        );
        let dst = DeviceMutPtr::from_buf_offset(
            &d.bufs.pre_tail,
            (seq_idx * HY41_DSA_LAYERS.len() + slot) * bytes,
        );
        memcpy_d2d_async(dst, src, bytes, stream)?;
        let mut masks = d.host.pre_tail_layers_captured.get();
        masks[seq_idx] |= 1u16 << slot;
        d.host.pre_tail_layers_captured.set(masks);
        Ok(())
    }

    /// Saves the chunk's normalized `ik` rows (post `token_key_norm`) of a DSA layer for one
    /// verify sequence so `execute_mtp_sync` can roll its IndexPool back to the accepted prefix.
    pub(super) fn dfly_capture_pool_ik(
        &self,
        il: usize,
        seq_idx: usize,
        num_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(slot) = HY41_DSA_LAYERS.iter().position(|&l| l == il) else {
            return Ok(());
        };
        let Some(d) = self.dfly.as_ref() else {
            return Ok(());
        };
        if d.host.verify_pending.is_none() {
            return Ok(());
        }
        if seq_idx >= DFLY_MAX_BATCH {
            bail!("DFly verify ik capture seq {seq_idx} >= batch {DFLY_MAX_BATCH}");
        }
        if num_tokens > DFLY_MAX_VERIFY {
            bail!("DFly verify ik capture tokens {num_tokens} > {DFLY_MAX_VERIFY}");
        }
        let Some(ib) = self.bufs.indexer.as_ref() else {
            return Ok(());
        };
        let row_bytes = HY41_INDEX_HEAD_DIM * 2;
        let src = DevicePtr::from_buf(&ib.d_idx_ik_norm);
        let dst = DeviceMutPtr::from_buf_offset(
            &d.bufs.ik_rows,
            (seq_idx * HY41_DSA_LAYERS.len() + slot) * DFLY_MAX_VERIFY * row_bytes,
        );
        memcpy_d2d_async(dst, src, num_tokens * row_bytes, stream)?;
        let mut masks = d.host.ik_layers_captured.get();
        masks[seq_idx] |= 1u16 << slot;
        d.host.ik_layers_captured.set(masks);
        Ok(())
    }

    /// Long-context DFly target verify: computes the sorted union of the `q_len` verify
    /// queries' DSA selections (`d_idx_sel`/`d_idx_sel_count`) and gathers only the union's
    /// latent KV rows into `d_kv_gather`, replacing the O(seq_len) gather-all/expand-all
    /// prefill path. Returns `(union_count, row_idx_ptr)` for the compact mask_mode=2
    /// attention; `None` when DFly is off. One 4-byte `union_count` D2H sync per DSA layer
    /// (only called for seq_len >= `DFLY_VERIFY_UNION_MIN_SEQ`).
    pub(super) fn dfly_verify_union_prepare(
        &self,
        il: usize,
        q_len: usize,
        q_start: usize,
        block_table: DevicePtr,
        stream: OnecatStream,
    ) -> Result<Option<(i32, *const i32)>> {
        let Some(d) = self.dfly.as_ref() else {
            return Ok(None);
        };
        if q_len == 0 || q_len > DFLY_MAX_VERIFY || q_len * HY41_INDEX_MAX_SEL > DFLY_VERIFY_UNION_CAP
        {
            bail!("DFly verify union q_len {q_len} out of 1..={DFLY_MAX_VERIFY}");
        }
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFly verify union requires IndexPool buffers"))?;
        dfly_union_indices(
            &OnecatHy41DflyUnionDesc {
                sel_idx: ib
                    .d_idx_sel
                    .as_ptr()
                    .cast::<u8>()
                    .wrapping_add(q_start * HY41_INDEX_MAX_SEL * 4)
                    .cast::<i32>(),
                sel_count: ib
                    .d_idx_sel_count
                    .as_ptr()
                    .cast::<u8>()
                    .wrapping_add(q_start * 4)
                    .cast::<i32>(),
                union_pos: d.bufs.verify_union_pos.as_mut_ptr().cast::<i32>(),
                row_idx: d.bufs.verify_union_row_idx.as_mut_ptr().cast::<i32>(),
                union_count: d.bufs.verify_union_count.as_mut_ptr().cast::<i32>(),
                num_tokens: q_len as i32,
                sel_stride: HY41_INDEX_MAX_SEL as i32,
                u_cap: DFLY_VERIFY_UNION_CAP as i32,
            },
            stream,
        )?;
        let mut u = [0i32; 1];
        memcpy_d2h_slice_async(
            &mut u,
            DevicePtr::from_buf(&d.bufs.verify_union_count),
            stream,
        )?;
        stream_sync(stream)?;
        let u = u[0];
        if u <= 0 {
            bail!("DFly verify union returned {u} keys (layer {il}, q_len {q_len})");
        }
        if u as usize > self.bufs.attn_cap_dsa {
            bail!(
                "DFly verify union {u} keys exceed DSA attention capacity {} (layer {il})",
                self.bufs.attn_cap_dsa
            );
        }
        // Route the DFly verify union gather through the Host-KV helper: original GPU
        // kernel on the Fast Path, hot-or-Host row resolution when overflow is active.
        self.kv_gather_sparse_latent(
            il,
            block_table,
            DevicePtr::from_buf(&d.bufs.verify_union_pos),
            DeviceMutPtr::from_buf(&self.bufs.d_kv_gather),
            u,
            stream,
        )?;
        Ok(Some((
            u,
            d.bufs.verify_union_row_idx.as_ptr().cast::<i32>(),
        )))
    }
}

// ============================================================================
// Draft forward, target verify, sync
// ============================================================================

include!("dfly_impl2.rs");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_roundtrip_known_values() {
        for v in [
            0.0f32, -0.0, 1.0, -1.0, 0.5, 2.0, 0.0625, 65504.0, 5.9604645e-8,
        ] {
            let bits = f32_to_f16(v);
            let back = f16_to_f32(bits);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back} (0x{bits:04x})");
        }
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(1e9), 0x7c00);
        assert_eq!(f32_to_f16(-1e9), 0xfc00);
    }

    #[test]
    fn fuse012_updates_first_three_rows_like_reference() {
        let hidden = 4usize;
        let mut blocks = vec![0.0f32; 4 * hidden];
        for (i, v) in blocks.iter_mut().enumerate() {
            *v = i as f32;
        }
        let fused = [10.0f32, 20.0, 30.0, 40.0];
        let gate = [1.0f32, 0.5, 0.0, -1.0];
        let gate1 = [2.0f32, 2.0, 2.0, 2.0];
        let gate2 = [0.0f32; 4];
        fuse012_apply(&mut blocks, 4, hidden, &fused, &gate, &gate1, &gate2);
        // row0: anchor + gate*fused
        for j in 0..hidden {
            assert!((blocks[j] - (j as f32 + gate[j] * fused[j])).abs() < 1e-5);
            assert!((blocks[hidden + j] - (4.0 + j as f32 + gate1[j] * fused[j])).abs() < 1e-5);
            assert!((blocks[2 * hidden + j] - (8.0 + j as f32)).abs() < 1e-5);
            assert_eq!(blocks[3 * hidden + j], 12.0 + j as f32);
        }
    }

    #[test]
    fn position_vectors_separate_logical_from_rope_delta() {
        // Plain text: delta=0, logical == rope.
        let (logical, rope) = dfly_position_vectors(2048, 0, 8);
        assert_eq!(logical, (2048..2056).collect::<Vec<i32>>());
        assert_eq!(rope, logical);
        // VLM decode after an image prompt: isotropic M-RoPE delta shifts only the rope
        // positions; causal masks / selection positions stay logical.
        let (logical, rope) = dfly_position_vectors(2049, 17, 8);
        assert_eq!(logical, (2049..2057).collect::<Vec<i32>>());
        assert_eq!(rope, (2066..2074).collect::<Vec<i32>>());
        // Draft block (k=7) follows the same rule.
        let (logical, rope) = dfly_position_vectors(100, 5, 7);
        assert_eq!(logical, (100..107).collect::<Vec<i32>>());
        assert_eq!(rope, (105..112).collect::<Vec<i32>>());
    }

    #[test]
    fn reuse_plan_dense_below_limit_and_snapshot_above() {
        // Dense path: union = 0..anchor+k, causal mask handles selection.
        let p = build_reuse_plan(10, 7, None).unwrap();
        assert!(p.dense);
        assert_eq!(p.union_positions, (0..17).collect::<Vec<i32>>());
        assert_eq!(p.history_len, 17);
        // Exactly at the dense limit.
        let p = build_reuse_plan(2048, 7, None).unwrap();
        assert!(p.dense);
        assert_eq!(p.union_positions.len(), 2055);
        // Snapshot path: history entries filtered to [0, anchor), sorted as stored, block appended.
        let mut snap = vec![-1i32; HY41_INDEX_MAX_SEL];
        snap[0] = 5;
        snap[1] = 100;
        snap[2] = 2050; // >= anchor -> filtered
        snap[3] = 7;
        let k = 3usize;
        let p = build_reuse_plan(2050, k, Some(&snap)).unwrap();
        assert!(!p.dense);
        assert_eq!(p.history_len, 3);
        assert_eq!(p.union_positions, vec![5, 100, 7, 2050, 2051, 2052]);
        assert_eq!(p.sel_count, vec![4, 5, 6]);
        let stride = DFLY_SEL_STRIDE;
        assert_eq!(&p.sel_idx[..6], &[0, 1, 2, 3, -1, -1]);
        assert_eq!(&p.sel_idx[stride..stride + 6], &[0, 1, 2, 3, 4, -1]);
        assert_eq!(&p.sel_idx[2 * stride..2 * stride + 6], &[0, 1, 2, 3, 4, 5]);
        // No history (all entries filtered): still emits the causal block for every query.
        let p = build_reuse_plan(2100, 2, Some(&vec![-1i32; 2048])).unwrap();
        assert_eq!(p.union_positions, vec![2100, 2101]);
        assert_eq!(p.sel_count, vec![1, 2]);
        assert!(build_reuse_plan(0, 0, None).is_err());
    }

    #[test]
    fn scale_down_slots_matches_per_slot_multiply() {
        let rows = DFLY_LC_RANK;
        let cols = DFLY_LC_INTER;
        // Small deterministic matrix: row r, col c -> f16 of (r*0.01 + c*0.001 - 1.0).
        let mut src = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                src.push(f32_to_f16(r as f32 * 0.01 + c as f32 * 0.001 - 1.0));
            }
        }
        let scales = [0.25f32, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0];
        let scaled = scale_down_proj_slots(&src, &scales).unwrap();
        assert_eq!(scaled.len(), 7 * rows * cols);
        for s in 0..7 {
            for r in [0usize, 17, 127] {
                for c in [0usize, 100, 3071] {
                    let got = f16_to_f32(scaled[s * rows * cols + r * cols + c]);
                    let want = f16_to_f32(src[r * cols + c]) * scales[s];
                    assert!(
                        (got - want).abs() <= want.abs() * 2e-3 + 1e-5,
                        "slot {s} ({r},{c}): {got} vs {want}"
                    );
                }
            }
        }
        assert!(scale_down_proj_slots(&src[..10], &scales).is_err());
    }

    #[test]
    fn confidence_head_matches_reference_formula() {
        let h = HY41_HIDDEN;
        let r = DFLY_LC_RANK;
        let mut w = vec![0.0f32; DFLY_CONF_IN];
        w[0] = 1.0;
        w[h] = 1.0;
        let mut hidden = vec![0.0f32; h];
        hidden[0] = 2.0;
        let mut low = vec![0.0f32; r];
        low[0] = -0.5;
        let score = confidence_score(&w, 0.25, &hidden, &low).unwrap();
        let want: f32 = 1.0 / (1.0 + (-(0.25f32 + 2.0 - 0.5)).exp());
        assert!((score - want).abs() < 1e-6);
        assert!(confidence_score(&w[..10], 0.0, &hidden, &low).is_err());
    }
}
