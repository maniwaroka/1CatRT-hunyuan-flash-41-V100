// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash M1 text-only geometry, weight descriptors and pure helpers.

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_plan::{ModelConfig, ModelFamily};

use crate::LinearWeight;

/// Fixed Hy4.1-flash text geometry (validated against `ModelConfig.hy41`).
pub const HY41_LAYERS: usize = 42;
pub const HY41_HIDDEN: usize = 3072;
pub const HY41_VOCAB: usize = 120_832;
pub const HY41_HC_MULT: usize = 4;
pub const HY41_FLAT_HIDDEN: usize = HY41_HC_MULT * HY41_HIDDEN;
pub const HY41_Q_LORA: usize = 1024;
pub const HY41_KV_LORA: usize = 512;
pub const HY41_QK_NOPE: usize = 192;
pub const HY41_QK_ROPE: usize = 64;
pub const HY41_QK_HEAD: usize = 256;
pub const HY41_V_HEAD: usize = 256;
/// Per-head `kv_b_proj` output width: `k_nope(192) + v(256)`.
pub const HY41_KV_EXPAND: usize = HY41_QK_NOPE + HY41_V_HEAD;
/// Per-token latent KV row: `kv_cmpr(512) + k_pe(64)`.
pub const HY41_KV_LATENT: usize = HY41_KV_LORA + HY41_QK_ROPE;
pub const HY41_SWA_WINDOW: usize = 512;
pub const HY41_NUM_EXPERTS: usize = 512;
pub const HY41_TOP_K: usize = 16;
pub const HY41_LATENT: usize = 1536;
pub const HY41_MOE_INTER: usize = 1536;
pub const HY41_DENSE_INTER: usize = 13_824;
pub const HY41_ENGRAM_HEADS: usize = 16;
pub const HY41_ENGRAM_ROW_DIM: usize = 96;
pub const HY41_ENGRAM_ROW_BYTES: usize = 100;
pub const HY41_ENGRAM_EPS: f32 = 1.192_092_9e-7;
/// M1 ships TP4 packs only.
pub const HY41_REQUIRED_TP: usize = 4;
/// Reference uses a pure causal mask for DSA layers while the sequence is `<= index_topk`.
pub const HY41_DSA_CAUSAL_LIMIT: usize = 2048;
/// Cap on persistent DSA prefill attention keys; longer histories are processed in
/// key segments with online-softmax accumulation so attention scratch is bounded.
pub const HY41_ATTN_SEG_KEYS: usize = 65_536;
/// M1.5 compressed IndexPool geometry (reference `_indexpool_mask`).
pub const HY41_INDEX_HEADS: usize = 16;
pub const HY41_INDEX_HEAD_DIM: usize = 128;
pub const HY41_INDEX_TOPK: usize = 2048;
pub const HY41_INDEX_N_TOP_POOL: usize = 511;
pub const HY41_INDEX_KPOOL: usize = 4;
pub const HY41_INDEX_MAX_SEL: usize = 2048;
pub const HY41_INDEX_QR_DIM: usize = 1024;
/// `1 / sqrt(index_head_dim * index_n_heads)` = 1/sqrt(2048) for the head-weight score.
pub const HY41_INDEX_HW_SCALE: f32 = 0.022_097_087;
/// DSA head pattern `[0,1,5,9,...]` (true = DSA, false = SWA).
pub const HY41_DSA_LAYERS: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Hy41Dims {
    pub num_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub hc_mult: usize,
    pub eps: f32,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub dsa_heads: usize,
    pub swa_heads: usize,
    pub local_dsa_heads: usize,
    pub local_swa_heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub qk_head: usize,
    pub v_head: usize,
    pub window: usize,
    pub theta_dsa: f64,
    pub theta_swa: f64,
    pub n_experts: usize,
    pub top_k: usize,
    pub latent: usize,
    pub moe_inter: usize,
    pub inter_local: usize,
    pub dense_inter: usize,
    pub dense_inter_local: usize,
    pub routed_scale: f32,
    pub swiglu_limit: f32,
    pub engram_layers: Vec<usize>,
    pub tokens_per_block: usize,
}

impl Hy41Dims {
    /// Derives and validates the M1 geometry from `ModelConfig.hy41`.
    pub fn from_config(cfg: &ModelConfig, tp_size: usize) -> Result<Self> {
        if cfg.family != ModelFamily::Hy41Flash {
            bail!("Hy41Dims requires ModelFamily::Hy41Flash, got {:?}", cfg.family);
        }
        let h = cfg
            .hy41
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ModelConfig.hy41 missing for Hy41Flash"))?;
        if tp_size != HY41_REQUIRED_TP {
            bail!(
                "Hy4.1-flash M1 pack requires --tp {HY41_REQUIRED_TP} (got tp_size={tp_size})"
            );
        }
        let expect = [
            ("num_hidden_layers", h.num_hidden_layers, HY41_LAYERS),
            ("hidden_size", h.hidden_size, HY41_HIDDEN),
            ("vocab_size", h.vocab_size, HY41_VOCAB),
            ("hc_mult", h.hc_mult, HY41_HC_MULT),
            ("dsa_num_heads", h.dsa_num_heads, 32),
            ("swa_num_heads", h.swa_num_heads, 64),
            ("q_lora_rank", h.q_lora_rank, HY41_Q_LORA),
            ("kv_lora_rank", h.kv_lora_rank, HY41_KV_LORA),
            ("qk_nope_head_dim", h.qk_nope_head_dim, HY41_QK_NOPE),
            ("qk_rope_head_dim", h.qk_rope_head_dim, HY41_QK_ROPE),
            ("v_head_dim", h.v_head_dim, HY41_V_HEAD),
            ("sliding_window", h.sliding_window, HY41_SWA_WINDOW),
            ("n_routed_experts", h.n_routed_experts, HY41_NUM_EXPERTS),
            ("num_experts_per_tok", h.num_experts_per_tok, HY41_TOP_K),
            ("moe_intermediate_size", h.moe_intermediate_size, HY41_MOE_INTER),
            ("routed_expert_hidden_size", h.routed_expert_hidden_size, HY41_LATENT),
            ("intermediate_size", h.intermediate_size, HY41_DENSE_INTER),
        ];
        for (name, got, want) in expect {
            if got != want {
                bail!("Hy4.1-flash M1 requires {name}={want}, config has {got}");
            }
        }
        if h.qk_head_dim != HY41_QK_HEAD {
            bail!("Hy4.1-flash M1 requires qk_head_dim=256, got {}", h.qk_head_dim);
        }
        if h.n_shared_experts != 1 {
            bail!("Hy4.1-flash M1 requires n_shared_experts=1, got {}", h.n_shared_experts);
        }
        if h.mlp_is_moe.len() != HY41_LAYERS || h.layer_is_dsa.len() != HY41_LAYERS {
            bail!(
                "Hy4.1-flash config layer tables incomplete: mlp={} dsa={}",
                h.mlp_is_moe.len(),
                h.layer_is_dsa.len()
            );
        }
        for i in 0..HY41_LAYERS {
            let want_dsa = HY41_DSA_LAYERS.contains(&i);
            let is_dsa = h.layer_is_dsa.get(i).copied().unwrap_or(false);
            if is_dsa != want_dsa {
                bail!(
                    "Hy4.1-flash config layer {i} must be {}, got is_dsa={is_dsa}",
                    if want_dsa { "DSA" } else { "SWA" }
                );
            }
        }
        if h.first_k_dense_replace != 1 || h.mlp_is_moe[0] {
            bail!("Hy4.1-flash M1 requires layer 0 dense and layers 1..41 MoE");
        }
        if h.mlp_is_moe[1..].iter().any(|&m| !m) {
            bail!("Hy4.1-flash M1 requires layers 1..41 MoE");
        }
        if h.swiglu_limit != 10.0 || (h.routed_scaling_factor - 3.998).abs() > 1e-4 {
            bail!(
                "Hy4.1-flash M1 requires swiglu_limit=10.0 and routed_scaling_factor=3.998, got {} / {}",
                h.swiglu_limit,
                h.routed_scaling_factor
            );
        }
        let engram_layers = h.engram_layers_0based.clone();
        if engram_layers != vec![1, 11, 21, 31] {
            bail!(
                "Hy4.1-flash M1 requires Engram layers [1,11,21,31], got {engram_layers:?}"
            );
        }
        Ok(Self {
            num_layers: HY41_LAYERS,
            hidden: HY41_HIDDEN,
            vocab: HY41_VOCAB,
            hc_mult: HY41_HC_MULT,
            eps: h.rms_norm_eps,
            hc_eps: h.hc_eps,
            hc_magnitude: h.hc_magnitude,
            dsa_heads: h.dsa_num_heads,
            swa_heads: h.swa_num_heads,
            local_dsa_heads: h.dsa_num_heads / tp_size,
            local_swa_heads: h.swa_num_heads / tp_size,
            q_lora: HY41_Q_LORA,
            kv_lora: HY41_KV_LORA,
            qk_nope: HY41_QK_NOPE,
            qk_rope: HY41_QK_ROPE,
            qk_head: HY41_QK_HEAD,
            v_head: HY41_V_HEAD,
            window: HY41_SWA_WINDOW,
            theta_dsa: h.rope_theta_dsa,
            theta_swa: h.rope_theta_swa,
            n_experts: HY41_NUM_EXPERTS,
            top_k: HY41_TOP_K,
            latent: HY41_LATENT,
            moe_inter: HY41_MOE_INTER,
            inter_local: HY41_MOE_INTER / tp_size,
            dense_inter: HY41_DENSE_INTER,
            dense_inter_local: HY41_DENSE_INTER / tp_size,
            routed_scale: h.routed_scaling_factor,
            swiglu_limit: h.swiglu_limit,
            engram_layers,
            tokens_per_block: 0,
        })
    }

    #[inline]
    pub fn is_dsa(&self, layer: usize) -> bool {
        HY41_DSA_LAYERS.contains(&layer)
    }

    #[inline]
    pub fn is_engram(&self, layer: usize) -> bool {
        self.engram_layers.contains(&layer)
    }

    #[inline]
    pub fn local_heads(&self, layer: usize) -> usize {
        if self.is_dsa(layer) {
            self.local_dsa_heads
        } else {
            self.local_swa_heads
        }
    }

    #[inline]
    pub fn engram_module(&self, layer: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == layer)
    }
}

/// A dense projection bound to the `.1cw` arena with an optional FP16 bias.
#[derive(Debug, Clone, Copy)]
pub struct Hy41Linear {
    pub weight: LinearWeight,
    pub bias: DevicePtr,
}

impl Hy41Linear {
    #[inline]
    pub fn new(weight: LinearWeight, bias: DevicePtr) -> Self {
        Self { weight, bias }
    }

    /// Runs `out[m, n] = x[m, k] @ W[n, k]^T (+ bias)` into FP16.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        sess: &Session,
        x: DevicePtr,
        out: onecat_ops::DeviceMutPtr,
        m: i32,
        ws: onecat_ops::DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if m <= 0 {
            return Ok(());
        }
        if self.bias.is_null() {
            self.weight.forward(
                sess,
                x.as_ptr(),
                out.as_mut_ptr(),
                m,
                ws.as_mut_ptr(),
                ws_bytes,
                stream,
            )
        } else {
            self.weight.forward_bias(
                sess,
                x.as_ptr(),
                self.bias.as_ptr(),
                out.as_mut_ptr(),
                m,
                ws.as_mut_ptr(),
                ws_bytes,
                stream,
            )
        }
    }

    /// Runs the projection with FP32 output (MoE router logits, indexer head weights).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fp32(
        &self,
        sess: &Session,
        x: DevicePtr,
        out: onecat_ops::DeviceMutPtr,
        m: i32,
        ws: onecat_ops::DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if m <= 0 {
            return Ok(());
        }
        match self.weight {
            LinearWeight::Fp16 { weight, n, k } => {
                let desc = onecat_ops::OnecatGemmFp16Desc {
                    a: x.as_ptr(),
                    b: weight.as_ptr(),
                    bias: self.bias.as_ptr(),
                    c: out.as_mut_ptr(),
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                };
                onecat_ops::linear::gemm_fp16(sess, &desc, stream)
            }
            LinearWeight::Hq8 {
                codes,
                scales,
                n,
                k,
            } => onecat_ops::linear::gemm_hq8(
                sess,
                &onecat_ops::OnecatHq8GemmDesc {
                    input: x.as_ptr(),
                    codes: codes.as_ptr(),
                    scales: scales.as_ptr(),
                    bias: self.bias.as_ptr(),
                    output: out.as_mut_ptr(),
                    workspace: ws.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    m,
                    n,
                    k,
                    out_fp32: true,
                },
                stream,
            ),
            _ => bail!("Hy41Linear::forward_fp32 requires FP16 or HQ8 weights"),
        }
    }
}

/// Persistent per-DSA-layer IndexPool host state (shared across the 12 DSA layers).
///
/// Invariant: `next_pos == tail_count + n_pools * 4`, where `n_pools` completed 4-token pools
/// have been written and `tail_count` (`0..4`) raw `ik` rows are buffered in `d_idx_tail_ik`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexerState {
    pub n_pools: usize,
    pub tail_count: usize,
    pub next_pos: usize,
}

/// Validated plan for one forward step with the IndexPool enabled.
#[derive(Debug, Clone, Copy)]
pub struct IndexerStepPlan {
    /// State to use while running this step's layers (reset to zero when `positions[0] == 0`).
    pub base: IndexerState,
    /// State committed after the forward pass succeeds.
    pub new_state: IndexerState,
}

/// Upper bound on completed pools for a context of `max_context` tokens.
#[inline]
pub fn indexer_max_pools(max_context: usize) -> usize {
    max_context.div_ceil(HY41_INDEX_KPOOL) + 2
}

/// Maximum indexer query-row tile for the tiled all-head score GEMM + selection path.
/// Full prefill chunks of 4096/8192 rows run 256-row tiles (M = 4096 rows in one GEMM,
/// the same shape as one per-head prefill GEMM); larger prefill chunks (512K/1M
/// context planner chunks) keep the tile proportional to `t_cap / 16` so the score/tmp
/// scratch stays bounded.
pub const HY41_INDEX_TILE_MAX_ROWS: usize = 256;

/// Query rows per indexer score/selection tile for a given `t_cap`.
pub fn indexer_tile_rows(t_cap: usize) -> usize {
    (t_cap / HY41_INDEX_HEADS).clamp(1, HY41_INDEX_TILE_MAX_ROWS)
}

/// Validates a single-sequence step against the persistent IndexPool state and plans the
/// pool/tail update. Resets state on a fresh prompt (`positions[0] == 0`); bails clear on
/// multi-sequence steps, non-contiguous positions, or prefix-cache/state mismatches.
#[allow(dead_code)]
pub fn plan_indexer_step(
    positions: &[i32],
    num_seqs: usize,
    state: &IndexerState,
) -> anyhow::Result<IndexerStepPlan> {
    if num_seqs != 1 {
        bail!(
            "Hy4.1 M1.5 IndexPool requires max-concurrency=1 (num_seqs=1), got {num_seqs}; \
             run with --max-concurrency 1 when --max-context > 2048"
        );
    }
    plan_indexer_segment(positions, state)
}

/// Plans one contiguous sequence segment (one sequence's rows in a possibly multi-sequence
/// step) against that sequence's persistent IndexPool state.
pub fn plan_indexer_segment(
    positions: &[i32],
    state: &IndexerState,
) -> anyhow::Result<IndexerStepPlan> {
    if positions.is_empty() {
        bail!("Hy4.1 M1.5 IndexPool: empty step positions");
    }
    let pos0 = positions[0];
    if pos0 < 0 {
        bail!("Hy4.1 M1.5 IndexPool: negative start position {pos0}");
    }
    for (i, &p) in positions.iter().enumerate() {
        if p != pos0 + i as i32 {
            bail!(
                "Hy4.1 M1.5 IndexPool: non-contiguous positions (positions[{i}]={p}, expected {})",
                pos0 + i as i32
            );
        }
    }
    let base = if pos0 == 0 {
        IndexerState::default()
    } else {
        let pos0 = pos0 as usize;
        if pos0 != state.next_pos {
            bail!(
                "Hy4.1 M1.5 IndexPool state mismatch: step starts at position {pos0}, state expects {} \
                 (prefix-cache hit or non-contiguous continuation is unsupported with --max-context > 2048; \
                 start a fresh prompt at position 0)",
                state.next_pos
            );
        }
        if state.tail_count >= HY41_INDEX_KPOOL
            || state.tail_count + state.n_pools * HY41_INDEX_KPOOL != state.next_pos
        {
            bail!(
                "Hy4.1 M1.5 IndexPool internal state invariant violated: n_pools={} tail_count={} next_pos={}",
                state.n_pools,
                state.tail_count,
                state.next_pos
            );
        }
        *state
    };
    let total = base.tail_count + positions.len();
    let groups = total / HY41_INDEX_KPOOL;
    let new_tail = total % HY41_INDEX_KPOOL;
    let new_state = IndexerState {
        n_pools: base.n_pools + groups,
        tail_count: new_tail,
        next_pos: base.next_pos + positions.len(),
    };
    let _ = new_tail;
    Ok(IndexerStepPlan { base, new_state })
}

/// SAFETY-equivalent pure-Rust IEEE-754 binary16 -> f32 conversion (no `unsafe`).
#[allow(dead_code)]
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: value = frac * 2^-24.
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_roundtrip_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
    }

    #[test]
    fn indexer_state_plans_prefill_chunks_and_decode() {
        // Fresh 2049-token prefill: 512 completed pools + 1 tail token.
        let pos: Vec<i32> = (0..2049).collect();
        let p1 = plan_indexer_step(&pos, 1, &IndexerState::default()).unwrap();
        assert_eq!((p1.new_state.n_pools, p1.new_state.tail_count), (512, 1));
        assert_eq!(p1.new_state.next_pos, 2049);
        // Three 1-token decodes only grow the tail (2,3), the 4th completes pool 512.
        let mut st = p1.new_state;
        for (i, (want_pools, want_tail)) in [(512, 2), (512, 3), (513, 0)].iter().enumerate() {
            let p = plan_indexer_step(&[2049 + i as i32], 1, &st).unwrap();
            assert_eq!((p.new_state.n_pools, p.new_state.tail_count), (*want_pools, *want_tail), "decode {i}");
            st = p.new_state;
        }
        assert_eq!(st.next_pos, 2052);
        // 2048+2048 chunked prefill produces 1024 pools and no tail.
        let p = plan_indexer_step(&(2048..4096).collect::<Vec<_>>(), 1, &st).unwrap_err();
        assert!(p.to_string().contains("state mismatch"));
        let p1 = plan_indexer_step(&(0..2048).collect::<Vec<_>>(), 1, &IndexerState::default()).unwrap();
        assert_eq!((p1.new_state.n_pools, p1.new_state.tail_count), (512, 0));
        let p2 = plan_indexer_step(&(2048..4096).collect::<Vec<_>>(), 1, &p1.new_state).unwrap();
        assert_eq!((p2.new_state.n_pools, p2.new_state.tail_count), (1024, 0));
        assert_eq!(p2.new_state.next_pos, 4096);
        // Fresh prompt starting at 0 resets a stale state.
        let p = plan_indexer_step(&[0, 1, 2], 1, &IndexerState { n_pools: 99, tail_count: 3, next_pos: 399 }).unwrap();
        assert_eq!((p.new_state.n_pools, p.new_state.tail_count, p.new_state.next_pos), (0, 3, 3));
        // Guards.
        assert!(plan_indexer_step(&[0, 1], 2, &IndexerState::default()).is_err());
        assert!(plan_indexer_step(&[0, 2], 1, &IndexerState::default()).is_err());
        assert!(plan_indexer_step(&[5], 1, &IndexerState::default()).is_err());
        assert_eq!(indexer_max_pools(4096), 1026);
        assert_eq!(indexer_max_pools(8192), 2050);
        assert_eq!(indexer_tile_rows(4096), 256);
        assert_eq!(indexer_tile_rows(8192), 256);
        assert_eq!(indexer_tile_rows(2048), 128);
        assert_eq!(indexer_tile_rows(1024), 64);
    }

    #[test]
    fn dsa_layer_table_matches_reference() {
        for i in 0..HY41_LAYERS {
            let expected = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41].contains(&i);
            assert_eq!(HY41_DSA_LAYERS.contains(&i), expected, "layer {i}");
        }
    }
}
