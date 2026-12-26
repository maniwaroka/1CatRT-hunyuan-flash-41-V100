// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash Host-KV FP8 E4M3 / HQ8-like A capacity & validation helpers.
//
// Authoritative Host-KV/L3 pages are FP16 (756 KiB/block), FP8 E4M3 static-scale-1.0 with
// no scales (378 KiB/block), or HQ8-like A (per-token int8 codes: cmpr512 + kpe64, plus two
// FP16 part scales; no WHT; 580 B/token = 9,280 B/layer/block = 389,760 B/page). The GPU
// hot pool and attention math always stay FP16 regardless of the host-page codec.

use anyhow::{Result, bail};

use crate::config::{EngineConfig, KvCodecKind};
use crate::host_kv_budget::{
    HostKvPlan, HY41_KV_LAYERS, HY41_KV_LATENT, GIB, kv_replica_group_size,
};
use crate::model_config::{ModelConfig, ModelFamily};

/// Compact authoritative host/L3 bytes for one Hy4.1-flash latent KV block across all 42
/// layers: `[layer][block_size tokens]`. Per-token row bytes:
///   * FP16: `576 * 2 = 1,152 B` (774,144 B/page at block16)
///   * FP8 E4M3: `576 * 1 = 576 B`, static scale 1.0, no scales (387,072 B/page)
///   * HQ8-like A (`Int8PerTokenHead`): 576 int8 codes (cmpr512+kpe64) + 2 FP16 part
///     scales = `580 B` per token (389,760 B/page); physical layer block is
///     `codes[block_size][576]` int8 followed by `scales[block_size][2]` fp16.
/// The GPU hot pool always stays FP16 regardless of the host-page codec.
#[inline]
pub const fn hy41_kv_page_bytes(block_size: usize, kv_codec: KvCodecKind) -> usize {
    let row_bytes = match kv_codec {
        KvCodecKind::Fp16 => HY41_KV_LATENT * 2,
        KvCodecKind::Fp8E4m3 => HY41_KV_LATENT,
        // 576 int8 codes (512 cmpr + 64 kpe) + 2 FP16 scales (4 B).
        KvCodecKind::Int8PerTokenHead => HY41_KV_LATENT + 4,
        _ => 0,
    };
    HY41_KV_LAYERS * block_size * row_bytes
}

/// Validates Hy4.1 quantized host-page codecs (`--kv-codec fp8_e4m3` or `hq8`/`int8`):
/// FP8/HQ8 only apply to the authoritative pinned Host-KV/L3 pages while attention's GPU
/// hot pool stays FP16, so either requires an active Host-KV tier (`--hicache-gb > 0` with
/// enough pinned host RAM). GPU-only KV stays FP16; pass `--kv-codec fp16` or omit
/// `--kv-codec`.
pub fn hy41_fp8_validate(
    model_cfg: &ModelConfig,
    kv_codec: KvCodecKind,
    host_kv: &HostKvPlan,
    hicache_cpu_gb: f32,
) -> Result<()> {
    if model_cfg.family != ModelFamily::Hy41Flash || host_kv.active_sparse_enabled() {
        return Ok(());
    }
    let label = match kv_codec {
        KvCodecKind::Fp8E4m3 => "--kv-codec fp8_e4m3 (FP8 host/L3 pages)".to_string(),
        KvCodecKind::Int8PerTokenHead => {
            "--kv-codec hq8|int8 (HQ8-like A: per-token int8 codes + 2 FP16 scales, no WHT)"
                .to_string()
        }
        _ => return Ok(()),
    };
    bail!(
        "hy41_flash {label} stores authoritative Host-KV/L3 KV pages in FP8/HQ8 quantized form \
         with an FP16 GPU hot pool and requires an active Host-KV tier: pass --hicache-gb > 0 \
         with enough pinned host RAM (got --hicache-gb {hicache_cpu_gb}); omit --kv-codec or \
         pass --kv-codec fp16 for GPU-only KV"
    )
}

/// True when the requested pinned Host-KV budget alone covers `min_blocks` Hy41 latent KV
/// blocks (replicated across TP ranks, so only `tp / replica_group` copies are budgeted).
pub fn hy41_host_kv_covers_ctx(
    model_cfg: &ModelConfig,
    config: &EngineConfig,
    min_blocks: usize,
) -> bool {
    if model_cfg.family != ModelFamily::Hy41Flash
        || !config.hicache_cpu_gb.is_finite()
        || config.hicache_cpu_gb <= 0.0
    {
        return false;
    }
    let Some(h) = model_cfg.hy41.as_ref() else {
        return false;
    };
    let kv_bytes = h.kv_lora_rank.saturating_add(h.qk_rope_head_dim);
    // Per-token authoritative Host/L3 row bytes: FP16 = 2 B/elem; FP8 E4M3 = 1 B/elem (no
    // scales); HQ8-like A = 1 B/elem int8 codes + 2 FP16 part scales (4 B).
    let row_bytes: usize = match config.kv_codec {
        KvCodecKind::Fp16 => kv_bytes.saturating_mul(2),
        KvCodecKind::Fp8E4m3 => kv_bytes,
        KvCodecKind::Int8PerTokenHead => kv_bytes.saturating_add(4),
        _ => return false,
    };
    let block_bytes = h
        .num_hidden_layers
        .saturating_mul(config.block_size)
        .saturating_mul(row_bytes);
    if block_bytes == 0 {
        return false;
    }
    let tp = config.tp_size.max(1);
    let reps = kv_replica_group_size(model_cfg, tp, 1);
    let unique_groups = (tp / reps.max(1)).max(1);
    let per_group_bytes = (config.hicache_cpu_gb as f64) * (GIB as f64)
        / (unique_groups as f64);
    (per_group_bytes / block_bytes as f64) as usize >= min_blocks
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::accel::SpecAccelPolicy;
    use crate::host_kv_budget::{
        HY41_MAX_HOT_BLOCKS, HostKvTierMode, resolve_host_kv_plan,
    };
    use crate::qsa_index::QsaIndexMode;

    fn mock_hy41_cfg() -> ModelConfig {
        let dsa_layers = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        let layer_types: Vec<&str> = (0..42)
            .map(|i| {
                if dsa_layers.contains(&i) {
                    "deepseek_sparse_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let mlp_types: Vec<&str> = (0..42)
            .map(|i| if i == 0 { "dense" } else { "sparse" })
            .collect();
        ModelConfig::from_json_value(&json!({
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "text_config": {
                "model_type": "hy_v4_flash",
                "vocab_size": 120832,
                "hidden_size": 3072,
                "num_hidden_layers": 42,
                "num_attention_heads": 64,
                "num_key_value_heads": 2,
                "max_position_embeddings": 1048576,
                "layer_types": layer_types,
                "mlp_layer_types": mlp_types,
                "engram_layer_ids": [1, 11, 21, 31],
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "routed_scaling_factor": 3.998,
                "rope_parameters": {
                    "deepseek_sparse_attention": {"rope_theta": 10000000.0, "mrope_section": [12, 10, 10], "mrope_interleaved": true},
                    "sliding_attention": {"rope_theta": 10000.0}
                }
            }
        }))
        .unwrap()
    }

    #[test]
    fn hy41_host_kv_plan_gives_100k_capacity_with_small_hot_pool() {
        let cfg = mock_hy41_cfg();
        assert_eq!(cfg.family, ModelFamily::Hy41Flash);
        assert_eq!(cfg.num_kv_layers(), 42);
        assert_eq!(
            ModelFamily::Hy41Flash.resolve_hicache_cpu_gb(24.0),
            (24.0, None),
            "--hicache-gb must reach the Hy41 Active Host KV planner"
        );
        assert_eq!(hy41_kv_page_bytes(16, KvCodecKind::Fp16), 774_144);
        assert_eq!(hy41_kv_page_bytes(16, KvCodecKind::Fp8E4m3), 387_072);
        assert_eq!(hy41_kv_page_bytes(16, KvCodecKind::Int8PerTokenHead), 389_760);
        assert_eq!(hy41_kv_page_bytes(16, KvCodecKind::Nvfp4Planar), 0);
        assert_eq!(kv_replica_group_size(&cfg, 4, 1), 4);
        let avail_vram = 4 * GIB;
        let native_blocks = 4_402;
        // 3 GiB unique shared budget -> 4,161 blocks < native GPU capacity: stays prefix-only.
        let small = resolve_host_kv_plan(
            &cfg, 3.0, true, KvCodecKind::Fp16, 16, 4, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(small.mode, HostKvTierMode::PrefixHiCacheOnly);
        let plan_cost = |gb: f32| {
            resolve_host_kv_plan(
                &cfg, gb, true, KvCodecKind::Fp16, 16, 4, 1, 1,
                SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
                QsaIndexMode::ReplicatedFp16,
            )
        };
        // 6 GiB shared = same 8,322-block/133,152-token capacity the old 24 GiB per-rank
        // private budget bought (4x host-RAM saving): one 6 GiB slab shared across TP4.
        let shared_6 = plan_cost(6.0);
        assert_eq!(shared_6.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(shared_6.total_virtual_blocks, 8_322);
        assert_eq!(shared_6.total_capacity_tokens, 133_152);
        assert_eq!(shared_6.active_host_bytes_per_rank, 6 * GIB);
        assert_eq!(shared_6.kv_replica_group_size, 4);
        // 24 GiB shared -> 33,288 blocks = 532,608 tokens (>=512K) with small hot pool.
        let plan = plan_cost(24.0);
        assert_eq!(plan.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(plan.total_virtual_blocks, 33_288);
        assert_eq!(plan.total_capacity_tokens, 532_608);
        assert!(plan.total_capacity_tokens >= 512 * 1024);
        assert!(plan.l1_hot_virtual_blocks <= HY41_MAX_HOT_BLOCKS);
        assert!(plan.l1_hot_virtual_blocks >= 64);
        assert_eq!(plan.active_host_bytes_per_rank, 24 * GIB);
        assert_eq!(plan.prefix_hicache_bytes_per_rank, 0);
        assert_eq!(plan.kv_replica_group_size, 4);
        assert!(plan.active_sparse_enabled());
        // 48 GiB shared -> 66,576 blocks = 1,065,216 tokens (>=1M).
        let plan_48 = plan_cost(48.0);
        assert_eq!(plan_48.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(plan_48.total_virtual_blocks, 66_576);
        assert_eq!(plan_48.total_capacity_tokens, 1_065_216);
        assert!(plan_48.total_capacity_tokens >= 1_048_576);
        assert_eq!(plan_48.active_host_bytes_per_rank, 48 * GIB);
        assert_eq!(plan_48.l1_hot_virtual_blocks, HY41_MAX_HOT_BLOCKS);
        // Prefix KV stays in the active host pool; no separate L2 prefix slab.
        assert_eq!(plan.prefix_kv_bytes_per_rank(true), 0);
        // FP8 E4M3 host/L3 pages: 378 KiB/block (2x blocks of FP16 at the same budget),
        // GPU hot pool remains FP16-sized (768 blocks at 4 GiB avail).
        let fp8_24 = resolve_host_kv_plan(
            &cfg, 24.0, true, KvCodecKind::Fp8E4m3, 16, 4, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(fp8_24.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(fp8_24.total_virtual_blocks, 66_576);
        assert_eq!(fp8_24.total_capacity_tokens, 1_065_216);
        assert!(fp8_24.total_capacity_tokens >= 1024 * 1024);
        assert_eq!(fp8_24.l1_hot_virtual_blocks, HY41_MAX_HOT_BLOCKS);
        assert_eq!(fp8_24.active_host_bytes_per_rank, 24 * GIB);
        assert_eq!(fp8_24.kv_replica_group_size, 4);
        assert_eq!(fp8_24.prefix_kv_bytes_per_rank(true), 0);
        let fp8_48 = resolve_host_kv_plan(
            &cfg, 48.0, true, KvCodecKind::Fp8E4m3, 16, 4, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(fp8_48.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(fp8_48.total_virtual_blocks, 133_152);
        assert_eq!(fp8_48.total_capacity_tokens, 2_130_432);
        // At 4 GiB test VRAM the per-virtual-block indexer/dir overhead of 133,152 virtual
        // blocks leaves room for ~3.28k hot blocks, below the 4096 upper bound.
        assert!(fp8_48.l1_hot_virtual_blocks <= HY41_MAX_HOT_BLOCKS);
        assert!(fp8_48.l1_hot_virtual_blocks >= 64);
        assert_eq!(fp8_48.active_host_bytes_per_rank, 48 * GIB);
        assert!(hy41_fp8_validate(&cfg, KvCodecKind::Fp8E4m3, &fp8_24, 24.0).is_ok());
        // FP8 requires an active Host-KV tier (--hicache-gb > 0 enough for host pages).
        let off = resolve_host_kv_plan(
            &cfg, 0.0, true, KvCodecKind::Fp8E4m3, 16, 4, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(off.mode, HostKvTierMode::Disabled);
        let err = hy41_fp8_validate(&cfg, KvCodecKind::Fp8E4m3, &off, 0.0).unwrap_err().to_string();
        assert!(err.contains("--kv-codec fp8_e4m3"), "{err}");
        assert!(err.contains("--hicache-gb > 0"), "{err}");
        assert!(err.contains("FP16 GPU hot pool"), "{err}");
        // Positive budget too small for host KV also rejects FP8 (no active tier).
        let tiny = resolve_host_kv_plan(
            &cfg, 1.0, true, KvCodecKind::Fp8E4m3, 16, 4, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(tiny.mode, HostKvTierMode::PrefixHiCacheOnly);
        assert!(hy41_fp8_validate(&cfg, KvCodecKind::Fp8E4m3, &tiny, 1.0).is_err());
        // FP16 still has no FP8-specific requirement.
        assert!(hy41_fp8_validate(&cfg, KvCodecKind::Fp16, &off, 0.0).is_ok());
        // HQ8-like A (`Int8PerTokenHead`): 580 B/token = 389,760 B/page -> 132,234 blocks
        // at 48 GiB; 66,117 blocks = 1,057,872 tokens at 24 GiB; 16,529 blocks at 6 GiB.
        let hq8 = |gb: f32| {
            resolve_host_kv_plan(
                &cfg, gb, true, KvCodecKind::Int8PerTokenHead, 16, 4, 1, 1,
                SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
                QsaIndexMode::ReplicatedFp16,
            )
        };
        let hq8_6 = hq8(6.0);
        assert_eq!(hq8_6.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(hq8_6.total_virtual_blocks, 16_529);
        assert_eq!(hq8_6.total_capacity_tokens, 264_464);
        assert!(hq8_6.l1_hot_virtual_blocks >= 768 && hq8_6.l1_hot_virtual_blocks <= HY41_MAX_HOT_BLOCKS);
        let hq8_24 = hq8(24.0);
        assert_eq!(hq8_24.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(hq8_24.total_virtual_blocks, 66_117);
        assert_eq!(hq8_24.total_capacity_tokens, 1_057_872);
        assert!(hq8_24.total_capacity_tokens >= 1024 * 1024);
        assert!(hq8_24.l1_hot_virtual_blocks >= 768 && hq8_24.l1_hot_virtual_blocks <= HY41_MAX_HOT_BLOCKS);
        assert_eq!(hq8_24.active_host_bytes_per_rank, 24 * GIB);
        assert_eq!(hq8_24.prefix_hicache_bytes_per_rank, 0);
        assert_eq!(hq8_24.kv_replica_group_size, 4);
        assert_eq!(hq8_24.prefix_kv_bytes_per_rank(true), 0);
        let hq8_48 = hq8(48.0);
        assert_eq!(hq8_48.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(hq8_48.total_virtual_blocks, 132_234);
        assert_eq!(hq8_48.total_capacity_tokens, 2_115_744);
        assert!(hq8_48.l1_hot_virtual_blocks >= 768 && hq8_48.l1_hot_virtual_blocks <= HY41_MAX_HOT_BLOCKS);
        assert_eq!(hq8_48.active_host_bytes_per_rank, 48 * GIB);
        // FP8 / FP16 capacities unchanged by the HQ8 addition.
        assert_eq!(fp8_24.total_virtual_blocks, 66_576);
        assert_eq!(plan.total_virtual_blocks, 33_288);
        // HQ8 validation: active host KV accepts; no active host KV rejects with hq8 label.
        assert!(hy41_fp8_validate(&cfg, KvCodecKind::Int8PerTokenHead, &hq8_24, 24.0).is_ok());
        let err_hq8 = hy41_fp8_validate(&cfg, KvCodecKind::Int8PerTokenHead, &off, 0.0)
            .unwrap_err()
            .to_string();
        assert!(err_hq8.contains("hq8|int8"), "{err_hq8}");
        assert!(err_hq8.contains("int8 codes + 2 FP16 scales"), "{err_hq8}");
        assert!(err_hq8.contains("FP16 GPU hot pool"), "{err_hq8}");
        assert!(err_hq8.contains("--hicache-gb > 0"), "{err_hq8}");
        assert!(err_hq8.contains("no WHT"), "{err_hq8}");
        assert!(hy41_fp8_validate(&cfg, KvCodecKind::Int8PerTokenHead, &tiny, 1.0).is_err());
        // Unsupported codecs cannot activate Hy41 host KV.
        let unsupported = resolve_host_kv_plan(
            &cfg, 24.0, true, KvCodecKind::Nvfp4Planar, 16, 4, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(unsupported.mode, HostKvTierMode::PrefixHiCacheOnly);
        // Covers-ctx helper counts HQ8 rows (576+4 B/token): 24 GiB -> 66,117 blocks.
        let ec = |codec: KvCodecKind| EngineConfig {
            tp_size: 4,
            block_size: 16,
            hicache_cpu_gb: 24.0,
            kv_codec: codec,
            ..EngineConfig::default()
        };
        assert!(hy41_host_kv_covers_ctx(&cfg, &ec(KvCodecKind::Int8PerTokenHead), 66_117));
        assert!(!hy41_host_kv_covers_ctx(&cfg, &ec(KvCodecKind::Int8PerTokenHead), 66_118));
        assert!(hy41_host_kv_covers_ctx(&cfg, &ec(KvCodecKind::Fp8E4m3), 66_576));
        assert!(hy41_host_kv_covers_ctx(&cfg, &ec(KvCodecKind::Fp16), 33_288));
        // TP2: replica group = 2 -> still one unique shared group (same capacity).
        let tp2 = resolve_host_kv_plan(
            &cfg, 24.0, true, KvCodecKind::Fp16, 16, 2, 1, 1,
            SpecAccelPolicy::MtpAutoregressive, 0, None, avail_vram, native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(tp2.active_host_bytes_per_rank, 24 * GIB);
        assert_eq!(tp2.total_virtual_blocks, 33_288);
        assert_eq!(tp2.kv_replica_group_size, 2);
    }
}
