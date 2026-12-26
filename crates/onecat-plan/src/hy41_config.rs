// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Tencent Hy4.1-flash (`model_type: hy_v4_flash`) config extension.
//
// This module is additive: it parses the Hy4.1-specific fields out of `config.json`
// without changing the generic `ModelConfig` contract for existing model families.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model_config::{ModelConfig, ModelFamily, QuantScheme};

/// Cheap family detector shared with `model_config::detect_family`.
pub fn is_hy41_family(arch: &str, model_type: &str) -> bool {
    let a = arch.to_ascii_lowercase();
    let m = model_type.to_ascii_lowercase();
    a.contains("hyv4flash")
        || m.contains("hy_v4_flash")
        || m.contains("hyv4flash")
        || m.contains("hy41")
        || a.contains("hy41")
}

/// M1.5 Compressed IndexPool geometry shared with the planner's prefix-state slot estimate.
/// The runner keeps 12 DSA layers of pooled keys `[12, max_pools, 128]` F16 plus an incomplete
/// 4-token group tail `[12, 4, 128]` F16 outside the KV blocks (host-RAM prefix snapshots).
pub const HY41_DSA_LAYER_COUNT: usize = 12;
pub const HY41_INDEX_KPOOL: usize = 4;
pub const HY41_INDEX_HEAD_DIM: usize = 128;
pub const HY41_INDEX_TAIL_ROWS: usize = 4;
/// DSA layers use the M1 causal path up to this total sequence length; the IndexPool (and its
/// external prefix state) activates only above it.
pub const HY41_INDEX_CAUSAL_LIMIT: usize = 2048;

fn u(v: &Value, key: &str, default: usize) -> usize {
    v.get(key).and_then(Value::as_u64).map_or(default, |x| x as usize)
}

fn f(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn b(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn i32v(v: &Value, key: &str, default: i32) -> i32 {
    v.get(key).and_then(Value::as_i64).map_or(default, |x| x as i32)
}

fn u64v(v: &Value, key: &str, default: u64) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(default)
}

fn strv(v: &Value, key: &str, default: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_string()
}

fn str_list(v: &Value, key: &str) -> Vec<String> {
    v.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn usize_list(v: &Value, key: &str) -> Vec<usize> {
    v.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_default()
}

/// Hy4.1-flash configuration, parsed to typed fields used by the Hy41 runner/planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Hy41Config {
    pub layer_is_dsa: Vec<bool>,
    pub layer_is_swa: Vec<bool>,
    pub mlp_is_moe: Vec<bool>,
    pub swa_pattern: Vec<u8>,

    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub rms_norm_eps: f32,

    pub dsa_num_heads: usize,
    pub swa_num_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub swa_qk_head_dim: usize,
    pub swa_v_head_dim: usize,
    pub sliding_window: usize,
    pub qk_norm: bool,
    pub gated_mla: bool,
    pub gating_type: String,
    pub learnable_sink: bool,
    pub sandwich_norm: bool,
    pub rope_theta_dsa: f64,
    pub rope_theta_swa: f64,
    pub mrope_section: [i32; 3],
    pub mrope_interleaved: bool,

    pub enable_ihc: bool,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub ihc_kernel_backend: String,

    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: usize,
    pub n_shared_experts: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub router_sigmoid: bool,
    pub router_expert_bias: bool,
    pub swiglu_limit: f32,

    pub use_dsa: bool,
    pub use_compressed_indexer: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub compressed_indexer_compress_ratio: usize,
    pub compressed_indexer_group_topk: usize,
    pub compressed_indexer_candidate_topk: usize,
    pub compressed_indexer_num_attention_heads: usize,
    pub compressed_indexer_head_dim: usize,
    pub compressed_indexer_key_pooling: String,
    pub compressed_indexer_skip_fine_select: bool,
    pub compressed_indexer_stage2_query_block_size: usize,
    pub compressed_indexer_teacher_pooling_type: String,

    pub engram_layers_1based: Vec<usize>,
    pub engram_layers_0based: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_n_embed_per_ngram: usize,
    pub engram_n_head_per_ngram: usize,
    pub engram_vocab_size: Vec<usize>,
    pub engram_pad_id: i32,
    pub engram_seed: u64,
    pub engram_fp8_embedding: bool,
    pub engram_head_vocab_sizes: Value,

    pub dfly_num_layers: usize,
    pub dfly_target_layers: Vec<usize>,
    pub dfly_target_kv_layers: Vec<usize>,
    pub dfly_block_size: usize,
    pub dfly_logit_correction_rank: usize,
    pub dfly_logit_correction_slots: usize,
    pub dfly_mask_token_id: i32,
    pub dfly_enable_confidence_head: bool,
    pub dfly_mlp_type: String,
    pub dfly_intermediate_size: usize,
    pub dfly_attn_causal: bool,
    pub dfly_attn_post_proj_norm: bool,
    pub dfly_sample_from_anchor: bool,
    pub dfly_use_mtp_fuse012: bool,
    pub dfly_mtp_fusion: String,
    pub dfly_enable_hidden_correction: bool,
    pub dfly_enable_logit_correction: bool,
    pub dfly_has_own_lm_head: bool,
    pub dfly_enable_lm_head_fp32: bool,
    pub dfly_enable_ihc: bool,
    /// `dfly_context_local_window` (official Hy4.1-flash: null). DFly2.1 reuse-index building
    /// currently only implements the null/zero-window path.
    pub dfly_context_local_window: Option<usize>,

    pub vision_hidden_size: usize,
    pub vision_intermediate_size: usize,
    pub vision_num_layers: usize,
    pub vision_num_heads: usize,
    pub vision_patch_size: usize,
    pub vision_out_hidden_size: usize,
    pub vision_spatial_merge_size: usize,
    pub vision_img_max_token_num: usize,
    pub vision_packed_seq_alignment: usize,
    pub vision_processor_class: String,

    pub quant_present: bool,
    pub dense_file: String,
    pub dense_format: String,
    pub experts_file: String,
    pub experts_slot_bytes: usize,
    pub experts_slots: usize,
    pub experts_layers: usize,
    pub experts_per_layer: usize,
    pub engram_file: String,
    pub engram_row_bytes: usize,
    pub engram_rows: usize,
    pub rest_file: String,
}

impl Default for Hy41Config {
    fn default() -> Self {
        Self {
            layer_is_dsa: Vec::new(),
            layer_is_swa: Vec::new(),
            mlp_is_moe: Vec::new(),
            swa_pattern: Vec::new(),
            vocab_size: 120_832,
            hidden_size: 3072,
            intermediate_size: 13_824,
            num_hidden_layers: 42,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            rms_norm_eps: 1e-5,
            dsa_num_heads: 32,
            swa_num_heads: 64,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_head_dim: 256,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            swa_qk_head_dim: 256,
            swa_v_head_dim: 256,
            sliding_window: 512,
            qk_norm: true,
            gated_mla: true,
            gating_type: "elementwise".to_string(),
            learnable_sink: true,
            sandwich_norm: true,
            rope_theta_dsa: 10_000_000.0,
            rope_theta_swa: 10_000.0,
            mrope_section: [12, 10, 10],
            mrope_interleaved: true,
            enable_ihc: true,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            ihc_kernel_backend: "naive".to_string(),
            first_k_dense_replace: 1,
            n_routed_experts: 512,
            num_experts_per_tok: 16,
            moe_intermediate_size: 1536,
            routed_expert_hidden_size: 1536,
            n_shared_experts: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 3.998,
            router_sigmoid: true,
            router_expert_bias: true,
            swiglu_limit: 10.0,
            use_dsa: true,
            use_compressed_indexer: true,
            index_n_heads: 16,
            index_head_dim: 128,
            index_topk: 2048,
            compressed_indexer_compress_ratio: 4,
            compressed_indexer_group_topk: 512,
            compressed_indexer_candidate_topk: 2048,
            compressed_indexer_num_attention_heads: 16,
            compressed_indexer_head_dim: 128,
            compressed_indexer_key_pooling: "gated".to_string(),
            compressed_indexer_skip_fine_select: true,
            compressed_indexer_stage2_query_block_size: 8192,
            compressed_indexer_teacher_pooling_type: "max".to_string(),
            engram_layers_1based: vec![2, 12, 22, 32],
            engram_layers_0based: vec![1, 11, 21, 31],
            engram_max_ngram_size: 3,
            engram_n_embed_per_ngram: 768,
            engram_n_head_per_ngram: 8,
            engram_vocab_size: vec![10_312_000, 10_312_000],
            engram_pad_id: 120_002,
            engram_seed: 0,
            engram_fp8_embedding: false,
            engram_head_vocab_sizes: Value::Null,
            dfly_num_layers: 5,
            dfly_target_layers: vec![25, 29, 33, 37, 41],
            dfly_target_kv_layers: vec![25, 29, 33, 37, 41],
            dfly_block_size: 8,
            dfly_logit_correction_rank: 128,
            dfly_logit_correction_slots: 7,
            dfly_mask_token_id: 120_009,
            dfly_enable_confidence_head: true,
            dfly_mlp_type: "dense".to_string(),
            dfly_intermediate_size: 9216,
            dfly_attn_causal: true,
            dfly_attn_post_proj_norm: true,
            dfly_sample_from_anchor: true,
            dfly_use_mtp_fuse012: true,
            dfly_mtp_fusion: "fuse012".to_string(),
            dfly_enable_hidden_correction: false,
            dfly_enable_logit_correction: true,
            dfly_has_own_lm_head: false,
            dfly_enable_lm_head_fp32: false,
            dfly_enable_ihc: false,
            dfly_context_local_window: None,
            vision_hidden_size: 1152,
            vision_intermediate_size: 4304,
            vision_num_layers: 27,
            vision_num_heads: 16,
            vision_patch_size: 16,
            vision_out_hidden_size: 3072,
            vision_spatial_merge_size: 2,
            vision_img_max_token_num: 4096,
            vision_packed_seq_alignment: 128,
            vision_processor_class: "HYV4FlashProcessor".to_string(),
            quant_present: false,
            dense_file: "dense.hq8".to_string(),
            dense_format: "HQ8PACK1".to_string(),
            experts_file: "experts.nvfp4.bin".to_string(),
            experts_slot_bytes: 3_981_328,
            experts_slots: 20_992,
            experts_layers: 41,
            experts_per_layer: 512,
            engram_file: "engram.int8.bin".to_string(),
            engram_row_bytes: 100,
            engram_rows: 660_006_416,
            rest_file: "rest.safetensors".to_string(),
        }
    }
}

impl Hy41Config {
    pub fn maybe_parse(
        family: ModelFamily,
        root: &Value,
        text: &Value,
    ) -> Result<Option<Self>> {
        if family == ModelFamily::Hy41Flash {
            Ok(Some(Self::from_json(root, text)?))
        } else {
            Ok(None)
        }
    }

    /// Applies Hy4.1 overrides onto the generic `ModelConfig` after parsing.
    pub fn apply_model_config_overrides(cfg: &mut ModelConfig) {
        let Some(h) = cfg.hy41.as_ref() else {
            return;
        };
        cfg.quant_scheme = QuantScheme::Nvfp4;
        cfg.quant_bits_per_weight = 4.5;
        cfg.head_dim = h.qk_head_dim;
        cfg.rotary_dim = h.qk_rope_head_dim;
        cfg.partial_rotary_factor =
            (h.qk_rope_head_dim as f64) / (h.qk_head_dim.max(1) as f64);
        // MLA cache is a 512-dim latent + 64 rope; use 2 generic KV heads x 256 dims to
        // keep the family-agnostic KV estimator in the right ballpark.
        cfg.num_key_value_heads = 2;
        cfg.mrope_section = Some(h.mrope_section);
        cfg.mrope_interleaved = Some(h.mrope_interleaved);
        cfg.dcp_enabled = false;
        cfg.shared_expert_intermediate_size = h.moe_intermediate_size;
        cfg.moe_latent_dim = h.routed_expert_hidden_size;
        cfg.moe_routed_scale = h.routed_scaling_factor;
        cfg.moe_act_tanh_clamp = h.swiglu_limit;
    }

    /// Hy4.1 linear-weight bytes per rank: NVFP4 latent experts + native HQ8-32M dense
    /// projections (1.0625 B/param: INT8 codes + FP16 per-32 scales; replicated + sharded).
    pub fn linear_bytes_per_rank(model_cfg: &ModelConfig, tp: f64, pp: f64) -> Option<f64> {
        let c = model_cfg.hy41.as_ref()?;
        let latent = c.routed_expert_hidden_size as f64;
        let moe_inter = c.moe_intermediate_size as f64;
        let h = c.hidden_size as f64;
        let num_moe = c.mlp_is_moe.iter().filter(|&&b| b).count() as f64;
        let num_dense = (c.mlp_is_moe.len() as f64 - num_moe).max(1.0);
        let expert_params = num_moe * (c.n_routed_experts as f64) * 3.0 * latent * moe_inter;
        let expert_bytes = (expert_params / (tp * pp)) * 0.5625;
        let num_layers = c.num_hidden_layers as f64;
        let num_dsa = c.layer_is_dsa.iter().filter(|&&b| b).count() as f64;
        let (num_swa, qk_head) = ((num_layers - num_dsa).max(0.0), c.qk_head_dim as f64);
        let qk_nope_v = (c.qk_nope_head_dim + c.v_head_dim) as f64;
        // Replicated dense: lm_head, q_a/kv_a, routed down/up, indexer projs, Engram projs.
        let indexer = c.index_topk as f64 * c.q_lora_rank as f64 + c.index_head_dim as f64 * h + c.index_n_heads as f64 * h;
        let replicated = h * (c.vocab_size as f64)
            + num_layers * h * (c.q_lora_rank as f64 + c.kv_lora_rank as f64 + c.qk_rope_head_dim as f64)
            + num_moe * 2.0 * latent * h
            + num_dsa * indexer
            + c.engram_layers_0based.len() as f64 * 5.0 * h * latent;
        // TP-sharded dense: q_b/kv_b/o_proj/linear_gate, dense MLP, shared experts.
        let qk_heads = c.dsa_num_heads as f64 * qk_head * num_dsa + c.swa_num_heads as f64 * qk_head * num_swa;
        let kv_b = (c.dsa_num_heads as f64 * num_dsa + c.swa_num_heads as f64 * num_swa) * qk_nope_v * c.kv_lora_rank as f64;
        let sharded = qk_heads * (c.q_lora_rank as f64 + 2.0 * h)
            + kv_b
            + num_dense * 3.0 * h * (c.intermediate_size as f64)
            + num_moe * 3.0 * h * moe_inter;
        const HQ8_BYTES_PER_PARAM: f64 = 1.0 + 2.0 / 32.0;
        let dense_bytes = (replicated + sharded / (tp * pp).max(1.0)) * HQ8_BYTES_PER_PARAM;
        Some(expert_bytes + dense_bytes)
    }

    pub fn local_moe_intermediate(model_cfg: &ModelConfig, tp: usize) -> usize {
        model_cfg
            .hy41
            .as_ref()
            .map_or(384, |c| (c.moe_intermediate_size / tp.max(1)).max(384))
    }

    /// Parses the Hy4.1 config extension from the root and `text_config` JSON objects.
    pub fn from_json(root: &Value, text: &Value) -> Result<Self> {
        let mut c = Self::default();
        c.vocab_size = u(text, "vocab_size", c.vocab_size);
        c.hidden_size = u(text, "hidden_size", c.hidden_size);
        c.intermediate_size = u(text, "intermediate_size", c.intermediate_size);
        c.num_hidden_layers = u(text, "num_hidden_layers", c.num_hidden_layers);
        c.max_position_embeddings = u(text, "max_position_embeddings", c.max_position_embeddings);
        c.tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        c.rms_norm_eps = f(text, "rms_norm_eps", c.rms_norm_eps as f64) as f32;

        c.dsa_num_heads = u(text, "num_attention_heads", c.dsa_num_heads);
        c.swa_num_heads = u(text, "swa_num_attention_heads", c.swa_num_heads);
        c.q_lora_rank = u(text, "q_lora_rank", c.q_lora_rank);
        c.kv_lora_rank = u(text, "kv_lora_rank", c.kv_lora_rank);
        c.qk_head_dim = u(text, "qk_head_dim", c.qk_head_dim);
        c.qk_nope_head_dim = u(text, "qk_nope_head_dim", c.qk_nope_head_dim);
        c.qk_rope_head_dim = u(text, "qk_rope_head_dim", c.qk_rope_head_dim);
        c.v_head_dim = u(text, "v_head_dim", c.v_head_dim);
        c.swa_qk_head_dim = u(text, "swa_qk_head_dim", c.qk_head_dim);
        c.swa_v_head_dim = u(text, "swa_v_head_dim", c.v_head_dim);
        c.sliding_window = u(text, "sliding_window", c.sliding_window);
        c.qk_norm = b(text, "qk_norm", c.qk_norm);
        c.gated_mla = b(text, "gated_mla", c.gated_mla);
        c.gating_type = strv(text, "gating_type", &c.gating_type);
        c.learnable_sink = b(text, "learnable_sink", c.learnable_sink);
        c.sandwich_norm = b(text, "sandwich_norm", c.sandwich_norm);

        let layer_types = str_list(text, "layer_types");
        if !layer_types.is_empty() {
            if layer_types.len() != c.num_hidden_layers {
                bail!(
                    "Hy41 layer_types length {} != num_hidden_layers {}",
                    layer_types.len(),
                    c.num_hidden_layers
                );
            }
            for (idx, t) in layer_types.iter().enumerate() {
                match t.as_str() {
                    "deepseek_sparse_attention" | "dsa" | "dsa_attention" => {
                        c.layer_is_dsa.push(true);
                        c.layer_is_swa.push(false);
                    }
                    "sliding_attention" | "swa" | "swa_attention" => {
                        c.layer_is_dsa.push(false);
                        c.layer_is_swa.push(true);
                    }
                    "full_attention" | "attention" | "mla" | "mla_attention" => {
                        c.layer_is_dsa.push(false);
                        c.layer_is_swa.push(false);
                    }
                    other => bail!("Hy41: unknown layer_type '{other}' at layer {idx}"),
                }
            }
        } else {
            // Conservative default matching Hy4.1's 3-SWA/1-DSA repeating pattern.
            for i in 0..c.num_hidden_layers {
                let dsa = matches!(i, 0 | 1 | 5 | 9 | 13 | 17 | 21 | 25 | 29 | 33 | 37 | 41);
                c.layer_is_dsa.push(dsa);
                c.layer_is_swa.push(!dsa);
            }
        }

        let mlp_types = str_list(text, "mlp_layer_types");
        if !mlp_types.is_empty() {
            if mlp_types.len() != c.num_hidden_layers {
                bail!(
                    "Hy41 mlp_layer_types length {} != num_hidden_layers {}",
                    mlp_types.len(),
                    c.num_hidden_layers
                );
            }
            c.mlp_is_moe = mlp_types.iter().map(|t| t != "dense").collect();
        } else {
            c.mlp_is_moe = (0..c.num_hidden_layers)
                .map(|i| i >= c.first_k_dense_replace)
                .collect();
        }
        if let Some(arr) = text.get("swa_pattern").and_then(Value::as_array) {
            c.swa_pattern = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as u8))
                .collect();
        }

        // Per-layer-type RoPE parameters.
        if let Some(rp) = text.get("rope_parameters") {
            if let Some(d) = rp.get("deepseek_sparse_attention") {
                c.rope_theta_dsa = f(d, "rope_theta", c.rope_theta_dsa);
                c.mrope_interleaved = b(d, "mrope_interleaved", c.mrope_interleaved);
                if let Some(sec) = d.get("mrope_section").and_then(Value::as_array)
                    && sec.len() == 3
                {
                    c.mrope_section = [
                        sec[0].as_i64().unwrap_or(12) as i32,
                        sec[1].as_i64().unwrap_or(10) as i32,
                        sec[2].as_i64().unwrap_or(10) as i32,
                    ];
                }
            }
            if let Some(s) = rp.get("sliding_attention") {
                c.rope_theta_swa = f(s, "rope_theta", c.rope_theta_swa);
            }
        }

        c.enable_ihc = b(text, "enable_ihc", c.enable_ihc);
        c.hc_mult = u(text, "hc_mult", c.hc_mult);
        c.hc_eps = f(text, "hc_eps", c.hc_eps as f64) as f32;
        c.hc_magnitude = f(text, "hc_magnitude", c.hc_magnitude as f64) as f32;
        c.ihc_kernel_backend = strv(text, "ihc_kernel_backend", &c.ihc_kernel_backend);

        c.first_k_dense_replace = u(text, "first_k_dense_replace", c.first_k_dense_replace);
        c.n_routed_experts = u(
            text,
            "n_routed_experts",
            u(text, "num_experts", c.n_routed_experts),
        );
        c.num_experts_per_tok = u(text, "num_experts_per_tok", c.num_experts_per_tok);
        c.moe_intermediate_size = u(text, "moe_intermediate_size", c.moe_intermediate_size);
        c.routed_expert_hidden_size =
            u(text, "routed_expert_hidden_size", c.routed_expert_hidden_size);
        c.n_shared_experts = u(text, "n_shared_experts", c.n_shared_experts);
        c.norm_topk_prob = b(text, "norm_topk_prob", c.norm_topk_prob);
        c.routed_scaling_factor =
            f(text, "routed_scaling_factor", c.routed_scaling_factor as f64) as f32;
        c.router_sigmoid = b(text, "moe_router_use_sigmoid", c.router_sigmoid);
        c.router_expert_bias =
            b(text, "moe_router_enable_expert_bias", c.router_expert_bias);
        c.swiglu_limit = f(text, "swiglu_limit", c.swiglu_limit as f64) as f32;

        c.use_dsa = b(text, "use_dsa", c.use_dsa);
        c.use_compressed_indexer = b(text, "use_compressed_indexer", c.use_compressed_indexer);
        c.index_n_heads = u(text, "index_n_heads", c.index_n_heads);
        c.index_head_dim = u(text, "index_head_dim", c.index_head_dim);
        c.index_topk = u(text, "index_topk", c.index_topk);
        c.compressed_indexer_compress_ratio = u(
            text,
            "compressed_indexer_compress_ratio",
            c.compressed_indexer_compress_ratio,
        );
        c.compressed_indexer_group_topk = u(
            text,
            "compressed_indexer_group_topk",
            c.compressed_indexer_group_topk,
        );
        c.compressed_indexer_candidate_topk = u(
            text,
            "compressed_indexer_candidate_topk",
            c.compressed_indexer_candidate_topk,
        );
        c.compressed_indexer_num_attention_heads = u(
            text,
            "compressed_indexer_num_attention_heads",
            c.compressed_indexer_num_attention_heads,
        );
        c.compressed_indexer_head_dim = u(
            text,
            "compressed_indexer_head_dim",
            c.compressed_indexer_head_dim,
        );
        c.compressed_indexer_key_pooling = strv(
            text,
            "compressed_indexer_key_pooling",
            &c.compressed_indexer_key_pooling,
        );
        c.compressed_indexer_skip_fine_select = b(
            text,
            "compressed_indexer_skip_fine_select",
            c.compressed_indexer_skip_fine_select,
        );
        c.compressed_indexer_stage2_query_block_size = u(
            text,
            "compressed_indexer_stage2_query_block_size",
            c.compressed_indexer_stage2_query_block_size,
        );
        c.compressed_indexer_teacher_pooling_type = strv(
            text,
            "compressed_indexer_teacher_pooling_type",
            &c.compressed_indexer_teacher_pooling_type,
        );

        c.engram_layers_1based = {
            let l = usize_list(text, "engram_layer_ids");
            if l.is_empty() {
                c.engram_layers_1based.clone()
            } else {
                l
            }
        };
        c.engram_layers_0based = c
            .engram_layers_1based
            .iter()
            .map(|&x| x.saturating_sub(1))
            .collect();
        c.engram_max_ngram_size = u(text, "engram_max_ngram_size", c.engram_max_ngram_size);
        c.engram_n_embed_per_ngram =
            u(text, "engram_n_embed_per_ngram", c.engram_n_embed_per_ngram);
        c.engram_n_head_per_ngram =
            u(text, "engram_n_head_per_ngram", c.engram_n_head_per_ngram);
        if let Some(v) = text.get("engram_vocab_size").and_then(Value::as_array) {
            c.engram_vocab_size = v
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect();
        }
        c.engram_pad_id = i32v(text, "engram_pad_id", c.engram_pad_id);
        c.engram_seed = u64v(text, "engram_seed", c.engram_seed);
        c.engram_fp8_embedding = b(text, "engram_fp8_embedding", c.engram_fp8_embedding);
        c.engram_head_vocab_sizes = text
            .get("engram_layer_head_vocab_sizes")
            .cloned()
            .unwrap_or(Value::Null);

        // DFly2.1 drafter fields live at the root config level.
        c.dfly_num_layers = u(root, "dfly_num_hidden_layers", c.dfly_num_layers);
        let tl = usize_list(root, "dfly_target_index_layer");
        if !tl.is_empty() {
            c.dfly_target_layers = tl;
        }
        let tkl = usize_list(root, "dfly_target_kv_layers");
        if !tkl.is_empty() {
            c.dfly_target_kv_layers = tkl;
        }
        c.dfly_block_size = u(root, "dfly_block_size", c.dfly_block_size);
        c.dfly_logit_correction_rank = u(
            root,
            "dfly_logit_correction_rank",
            c.dfly_logit_correction_rank,
        );
        c.dfly_logit_correction_slots = u(
            root,
            "dfly_logit_correction_num_slots",
            c.dfly_logit_correction_slots,
        );
        c.dfly_mask_token_id = i32v(root, "dfly_mask_token_id", c.dfly_mask_token_id);
        c.dfly_enable_confidence_head =
            b(root, "dfly_enable_confidence_head", c.dfly_enable_confidence_head);
        c.dfly_mlp_type = strv(root, "dfly_mlp_type", &c.dfly_mlp_type);
        c.dfly_intermediate_size =
            u(root, "dfly_intermediate_size", c.dfly_intermediate_size);
        c.dfly_attn_causal = b(root, "dfly_attn_causal", c.dfly_attn_causal);
        c.dfly_attn_post_proj_norm =
            b(root, "dfly_attn_post_proj_norm", c.dfly_attn_post_proj_norm);
        c.dfly_sample_from_anchor =
            b(root, "dfly_sample_from_anchor", c.dfly_sample_from_anchor);
        c.dfly_use_mtp_fuse012 =
            b(root, "dfly_use_mtp_fuse012", c.dfly_use_mtp_fuse012);
        c.dfly_mtp_fusion = strv(root, "dfly_mtp_fusion", &c.dfly_mtp_fusion);
        c.dfly_enable_hidden_correction =
            b(root, "dfly_enable_hidden_correction", c.dfly_enable_hidden_correction);
        c.dfly_enable_logit_correction =
            b(root, "dfly_enable_logit_correction", c.dfly_enable_logit_correction);
        c.dfly_has_own_lm_head = b(root, "dfly_has_own_lm_head", c.dfly_has_own_lm_head);
        c.dfly_enable_lm_head_fp32 =
            b(root, "dfly_enable_lm_head_fp32", c.dfly_enable_lm_head_fp32);
        c.dfly_enable_ihc = b(root, "dfly_enable_ihc", c.dfly_enable_ihc);
        c.dfly_context_local_window = root
            .get("dfly_context_local_window")
            .and_then(Value::as_u64)
            .map(|v| v as usize);

        c.vision_processor_class = {
            let p = strv(root, "processor_class", &c.vision_processor_class);
            if let Some(pt) = root
                .get("processor_config")
                .and_then(|v| v.get("processor_class"))
                .and_then(Value::as_str)
            {
                pt.to_string()
            } else {
                p
            }
        };
        if let Some(vc) = root.get("vision_config") {
            c.vision_hidden_size = u(vc, "hidden_size", c.vision_hidden_size);
            c.vision_intermediate_size = u(vc, "intermediate_size", c.vision_intermediate_size);
            c.vision_num_layers = u(vc, "num_hidden_layers", c.vision_num_layers);
            c.vision_num_heads = u(vc, "num_attention_heads", c.vision_num_heads);
            c.vision_patch_size = u(vc, "patch_size", c.vision_patch_size);
            c.vision_out_hidden_size = u(vc, "out_hidden_size", c.vision_out_hidden_size);
            c.vision_spatial_merge_size =
                u(vc, "spatial_merge_size", c.vision_spatial_merge_size);
            c.vision_img_max_token_num =
                u(vc, "img_max_token_num", c.vision_img_max_token_num);
            c.vision_packed_seq_alignment =
                u(vc, "packed_seq_alignment", c.vision_packed_seq_alignment);
        }

        if let Some(q) = root.get("hy41_quant") {
            c.quant_present = true;
            let packs = q.get("packs").unwrap_or(q);
            if let Some(d) = packs.get("dense") {
                c.dense_file = strv(d, "file", &c.dense_file);
                c.dense_format = strv(d, "format", &c.dense_format);
            }
            if let Some(e) = packs.get("experts") {
                c.experts_file = strv(e, "file", &c.experts_file);
                c.experts_slot_bytes = u(e, "slot_bytes", c.experts_slot_bytes);
                c.experts_slots = u(e, "slots", c.experts_slots);
            }
            if let Some(eg) = packs.get("engram") {
                c.engram_file = strv(eg, "file", &c.engram_file);
                c.engram_row_bytes = u(eg, "row_bytes", c.engram_row_bytes);
            }
            if let Some(r) = packs.get("rest") {
                c.rest_file = strv(r, "file", &c.rest_file);
            }
            if let Some(recipe) = q.get("recipe") {
                if let Some(ex) = recipe.get("routed_experts").and_then(Value::as_str)
                    && !ex.to_ascii_lowercase().contains("nvfp4")
                {
                    bail!("Hy41 hybrid pack routed_experts recipe is not NVFP4: {ex}");
                }
                if let Some(dn) = recipe.get("dense_projections").and_then(Value::as_str)
                    && !dn.to_ascii_uppercase().contains("HQ8")
                {
                    bail!("Hy41 hybrid pack dense recipe is not HQ8: {dn}");
                }
            }
        }

        Ok(c)
    }

    pub fn engram_layer_count(&self) -> usize {
        self.engram_layers_0based.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_minimal_hy41_fields() {
        let root = json!({
            "model_type": "hy_v4_flash",
            "text_config": {
                "model_type": "hy_v4_flash",
                "num_hidden_layers": 4,
                "layer_types": [
                    "deepseek_sparse_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention"
                ],
                "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                "engram_layer_ids": [2],
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "routed_scaling_factor": 3.998,
                "rope_parameters": {
                    "deepseek_sparse_attention": {"rope_theta": 10000000.0, "mrope_section": [12,10,10], "mrope_interleaved": true},
                    "sliding_attention": {"rope_theta": 10000.0}
                }
            },
            "dfly_num_hidden_layers": 5,
            "vision_config": {"hidden_size": 1152, "num_hidden_layers": 27}
        });
        let text = root.get("text_config").unwrap();
        let c = Hy41Config::from_json(&root, text).unwrap();
        assert_eq!(c.num_hidden_layers, 4);
        assert_eq!(c.layer_is_dsa, vec![true, false, false, false]);
        assert_eq!(c.mlp_is_moe, vec![false, true, true, true]);
        assert_eq!(c.engram_layers_0based, vec![1]);
        assert_eq!(c.dsa_num_heads, 32);
        assert_eq!(c.swa_num_heads, 64);
        assert_eq!(c.sliding_window, 512);
        assert_eq!(c.routed_scaling_factor, 3.998);
        assert_eq!(c.vision_num_layers, 27);
    }

    #[test]
    fn family_detector_accepts_hy41_names() {
        assert!(is_hy41_family(
            "HYV4FlashForConditionalGeneration",
            "hy_v4_flash"
        ));
        assert!(!is_hy41_family("Qwen3ForCausalLM", "qwen3"));
    }
}
