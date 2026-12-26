// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Planner tests for `--kv-codec` / `--hicache-gb` on a fixed-layout family.

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::SM70ExecutionPlan;
use crate::{EngineConfig, KvCodecKind, ModelConfig, PrefixStateKind};

const GIB: u64 = 1024 * 1024 * 1024;

fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 31 * GIB,
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

fn deepseek_v41_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "head_dim": 192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

fn hy41_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": {
            "model_type": "hy_v4_flash",
            "vocab_size": 120832,
            "hidden_size": 3072,
            "num_hidden_layers": 42,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "head_dim": 64,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false
        }
    }))
    .unwrap()
}

fn qwen4_moe_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }))
    .unwrap()
}

fn qwen25_fp16_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": false
    }))
    .unwrap()
}

fn dsv41_plan(cfg: &EngineConfig) -> anyhow::Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve(cfg, &full_mesh_v100s(4), &deepseek_v41_cfg())
}

fn dsv41_pp4_tp4_cfg() -> EngineConfig {
    EngineConfig {
        tp_size: 4,
        pp_size: 4,
        ..EngineConfig::default()
    }
}

#[test]
fn dsv41_reports_the_fixed_int8_kv_codec_and_rejects_other_codecs() {
    // The CLI default `fp16` is a no-op here: the plan reports the INT8 layout the rank stores.
    let default_plan = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    assert_eq!(default_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(default_plan.kernels.kv_codec, "int8_per_token_head");
    assert_eq!(
        default_plan.kernels.attention,
        "flash_v100_mla_dcp_int8_sm70"
    );
    let manifest = default_plan.manifest_string();
    let kv_line = manifest
        .lines()
        .find(|l| l.contains("[7] KV Codec"))
        .expect("[7] KV Codec line must be present");
    assert!(
        kv_line.contains("[7] KV Codec   : int8_per_token_head"),
        "got: {kv_line}"
    );
    let plan_json = serde_json::to_value(&default_plan).unwrap();
    assert_eq!(plan_json["kv_codec"], "int8_per_token_head");

    // `--kv-codec int8` matches the fixed layout, so it changes nothing.
    let int8_plan = dsv41_plan(&EngineConfig {
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();
    assert_eq!(int8_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(
        int8_plan.vram.num_kv_blocks,
        default_plan.vram.num_kv_blocks
    );

    // Any other codec used to be accepted and silently ignored.
    for codec in [KvCodecKind::Fp8E4m3, KvCodecKind::Nvfp4Planar] {
        let err = dsv41_plan(&EngineConfig {
            kv_codec: codec,
            ..dsv41_pp4_tp4_cfg()
        })
        .expect_err("a codec the family cannot store must be rejected");
        assert!(
            err.to_string().contains(&format!(
                "deepseek_v41 stores a fixed int8_per_token_head KV cache, so it does not support --kv-codec {}",
                codec.as_str()
            )),
            "got: {err:#}"
        );
    }

    // A family with a selectable codec keeps echoing the request.
    let q4_int8 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_int8.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(q4_int8.kernels.kv_codec, "int8_per_token_head");
}

#[test]
fn dsv41_drops_the_hicache_budget_and_reports_zero() {
    let plain = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    let with_hicache = dsv41_plan(&EngineConfig {
        hicache_cpu_gb: 64.0,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();

    // The family has no host KV offload path, so rank init never allocates an L2 slab.
    assert_eq!(with_hicache.hicache_cpu_gb, 0.0);
    assert_eq!(with_hicache.vram.num_kv_blocks, plain.vram.num_kv_blocks);
    assert_eq!(with_hicache.vram.kv_cache_bytes, plain.vram.kv_cache_bytes);
    assert_eq!(
        with_hicache.vram.activation_workspace_bytes,
        plain.vram.activation_workspace_bytes
    );
    assert_eq!(
        with_hicache.vram.gdn_state_bytes,
        plain.vram.gdn_state_bytes
    );
    assert_eq!(
        serde_json::to_value(&with_hicache).unwrap()["hicache_cpu_gb"],
        0.0
    );

    // A family with a host offload path keeps the requested budget untouched.
    let q4_hicache = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            hicache_cpu_gb: 64.0,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_hicache.hicache_cpu_gb, 64.0);
}

#[test]
fn max_context_error_only_suggests_a_kv_codec_switch_while_fp16() {
    // A fixed INT8 family cannot gain capacity from `--kv-codec int8`.
    let err = dsv41_plan(&EngineConfig {
        max_context: 100_000_000,
        strict_plan: true,
        ..dsv41_pp4_tp4_cfg()
    })
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        err.contains("requested max_context=100000000"),
        "got: {err}"
    );
    assert!(!err.contains("switch --kv-codec int8"), "got: {err}");

    // An FP16 family still gets the hint, and it is real advice: the same request fits once INT8.
    let hw2 = full_mesh_v100s(2);
    let million = EngineConfig {
        tp_size: 2,
        max_context: 1_048_576,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let fp16_err = SM70ExecutionPlan::resolve(&million, &hw2, &qwen25_fp16_cfg())
        .expect_err("a 1M FP16 context must exceed the hard ceiling")
        .to_string();
    assert!(
        fp16_err.contains("requested max_context=1048576"),
        "got: {fp16_err}"
    );
    assert!(
        fp16_err.contains("switch --kv-codec int8"),
        "got: {fp16_err}"
    );
    assert!(
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                kv_codec: KvCodecKind::Int8PerTokenHead,
                ..million
            },
            &hw2,
            &qwen25_fp16_cfg(),
        )
        .is_ok()
    );

    // A family that already stores INT8 cannot gain from the hint, so it is left out.
    let impossible = EngineConfig {
        tp_size: 2,
        max_context: 100_000_000,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let int8_err = SM70ExecutionPlan::resolve(
        &EngineConfig {
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..impossible
        },
        &hw2,
        &qwen25_fp16_cfg(),
    )
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        int8_err.contains("requested max_context=100000000"),
        "got: {int8_err}"
    );
    assert!(
        !int8_err.contains("switch --kv-codec int8"),
        "got: {int8_err}"
    );
}

#[test]
fn yarn_parses_original_max_position_embeddings_independently_of_max_context() {
    let flash_next = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 262144,
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    }))
    .unwrap();
    assert!((flash_next.yarn_factor - 4.0).abs() < 1e-9);
    assert_eq!(flash_next.yarn_original_max_position_embeddings, 262_144);
    assert_eq!(flash_next.rotary_dim, 64);

    let rope_scaling = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768
        }
    }))
    .unwrap();
    assert!((rope_scaling.yarn_factor - 4.0).abs() < 1e-9);
    assert_eq!(rope_scaling.yarn_original_max_position_embeddings, 32_768);
}

#[test]
fn muse_glimmer_plan_resolves_nvfp4_and_bf16_defaults() {
    use crate::{CommAccelPolicy, ModelFamily, QuantScheme, SpecAccelPolicy};

    let hw4 = full_mesh_v100s(4);
    let mut nvfp4 = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_algo": "MIXED_PRECISION", "producer": "modelopt",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4"}}},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 202048,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128
        }
    }))
    .unwrap();
    assert_eq!(nvfp4.family, ModelFamily::MuseGlimmer);
    assert_eq!(nvfp4.quant_scheme, QuantScheme::Nvfp4);
    assert_eq!(
        (nvfp4.unpadded_vocab_size, nvfp4.vocab_size),
        (202048, 202240)
    );
    assert!(nvfp4.attn_output_gate && nvfp4.gemma_rms_norm);
    assert_eq!(crate::capacity::extra_mtp_kv_layers(&nvfp4, 7, 4, None), 10);
    assert_eq!(crate::capacity::extra_mtp_kv_layers(&nvfp4, 0, 4, None), 0);

    nvfp4.has_dflash2 = true;
    let cfg = EngineConfig {
        tp_size: 4,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw4, &nvfp4).unwrap();
    assert_eq!(plan.dcp_size, 1);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::DirectPushArRmsNorm);
    assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert_eq!(plan.mtp_steps, 7);

    let bad_kv = EngineConfig {
        kv_codec: KvCodecKind::Tq4Nc,
        ..cfg.clone()
    };
    assert!(SM70ExecutionPlan::resolve(&bad_kv, &hw4, &nvfp4).is_err());

    let bf16 = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForCausalLM"],
        "model_type": "muse_glimmer",
        "vocab_size": 202048,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 52,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128
    }))
    .unwrap();
    assert_eq!(bf16.quant_scheme, QuantScheme::Fp16);
    let plan_bf16 = SM70ExecutionPlan::resolve(&cfg, &hw4, &bf16).unwrap();
    assert_eq!(
        plan_bf16.accel.comm.policy,
        CommAccelPolicy::DirectPushArRmsNorm
    );
    assert_eq!(plan_bf16.accel.spec.policy, SpecAccelPolicy::None);
    assert_eq!(plan_bf16.dcp_size, 1);
}
#[test]
fn sm86_tp2_nvlink_plan_and_mixed_sm_rejection() {
    use crate::{CommAccelPolicy, GemmAccelPolicy, QuantScheme};

    let hw2: Vec<DeviceInfo> = (0..2)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 8,
            sm_minor: 6,
            sm_count: 82,
            sm_clock_mhz: 1695,
            mem_clock_mhz: 9751,
            total_vram_bytes: 48 * GIB,
            free_vram_bytes: 47 * GIB,
            nvlink_peers_mask: 0b11 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "NVIDIA GeForce RTX 3090".to_string(),
        })
        .collect();

    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
    }))
    .unwrap();
    assert_eq!(model.quant_scheme, QuantScheme::Fp8Block);

    let cfg = EngineConfig {
        tp_size: 2,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw2, &model).unwrap();
    assert_eq!(plan.sm_version, "SM86");
    assert!(plan.kernels.gemm.contains("sm86"));
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::P2pLl1Rtt);

    // Mixed SM70 + SM86 device group must fail strictly.
    let mut mixed = hw2;
    mixed[1].sm_major = 7;
    mixed[1].sm_minor = 0;
    assert!(SM70ExecutionPlan::resolve(&cfg, &mixed, &model).is_err());
}

#[test]
fn sharded_qsa_needs_the_sm70_scorer_on_every_rank() {
    let mut hw = full_mesh_v100s(2);
    let mut model = qwen4_moe_cfg();
    model.qsa_indexer = crate::QsaIndexer::Present {
        rows: 640,
        dim: 128,
    };
    let cfg = EngineConfig {
        tp_size: 2,
        strict_plan: false,
        max_context: 4096,
        ..EngineConfig::default()
    };
    let plan = |devices: &[DeviceInfo], qsa_index| {
        let policy = crate::SchedulerPolicyConfig {
            qsa_index,
            ..Default::default()
        };
        SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, devices, &model, true, policy)
    };
    use crate::QsaIndexMode::{ReplicatedFp16, ShardedFp16, ShardedInt8};
    plan(&hw, ShardedFp16).unwrap();
    for i in [1, 0] {
        (hw[i].sm_major, hw[i].sm_minor) = (8, 6);
        for mode in [ShardedFp16, ShardedInt8] {
            let err = plan(&hw, mode).unwrap_err();
            assert!(err.to_string().contains("requires SM70"), "{err}");
        }
    }
    plan(&hw, ReplicatedFp16).unwrap();
}

/// With the KV pool itself backed by host RAM, cached text stays in that pool, and what runs out
/// first is the recurrent states that make it usable. The prefix share of the budget is theirs.
#[test]
fn a_host_backed_kv_pool_leaves_its_prefix_share_to_the_states() {
    let q4 = |hicache_cpu_gb: f32| {
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                tp_size: 4,
                hicache_cpu_gb,
                ..EngineConfig::default()
            },
            &full_mesh_v100s(4),
            &qwen4_moe_cfg(),
        )
        .unwrap()
    };
    let plan = q4(120.0);
    assert!(plan.host_kv.active_sparse_enabled());
    let share = plan.host_kv.prefix_hicache_bytes_per_rank;
    assert_eq!(share * 4, 30 * GIB, "a quarter of the budget");
    assert_eq!(plan.host_kv.prefix_kv_bytes_per_rank(true), 0);
    // The runner measures again and may keep the pool on the GPU: evicted text then needs its
    // copies, and has the share the pool would have taken.
    assert_eq!(plan.host_kv.prefix_kv_bytes_per_rank(false) * 4, 90 * GIB);
    let state = &plan.prefix_state;
    assert!(state.l2_host_bytes_per_rank <= share);
    assert!(state.l2_host_bytes_per_rank + state.host_bytes_per_slot > share);

    // A budget too small to back the pool keeps both kinds of entries in the prefix share.
    let small = q4(2.0);
    assert!(!small.host_kv.active_sparse_enabled());
    assert_eq!(
        small.host_kv.prefix_kv_bytes_per_rank(false),
        small.host_kv.prefix_hicache_bytes_per_rank
    );
    assert!(
        small.prefix_state.l2_host_bytes_per_rank * 2
            <= small.host_kv.prefix_hicache_bytes_per_rank
    );
}

/// Hy4.1 prefix caching is enabled at every context. Up to the 2048-token DSA causal limit the
/// runner keeps no IndexPool state and the engine uses the pure-attention radix path; above it
/// the M1.5 IndexPool state is snapshotted in host RAM (0 GPU bytes, so KV capacity is intact).
#[test]
fn hy41_prefix_cache_enabled_at_all_contexts_with_host_ram_indexpool_state() {
    let cfg = hy41_cfg();
    let devices = full_mesh_v100s(4);
    let plan_at = |max_context: usize| {
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                tp_size: 4,
                max_context,
                kv_codec: KvCodecKind::Fp16,
                ..EngineConfig::default()
            },
            &devices,
            &cfg,
        )
        .unwrap()
    };

    let short = plan_at(2048);
    assert!(short.enable_prefix_cache, "short-context prefix cache must stay on");
    assert_eq!(short.prefix_state.kind, PrefixStateKind::None);
    assert_eq!(short.prefix_state.gpu_bytes_per_slot, 0);
    assert_eq!(short.prefix_state.host_bytes_per_slot, 0);
    assert_eq!(short.prefix_state.l1_gpu_slots, 0);
    assert!(short.prefix_state.l2_host_slots == 0);

    let long = plan_at(8192);
    assert!(long.enable_prefix_cache, ">2048 prefix cache must be enabled");
    assert_eq!(long.prefix_state.kind, PrefixStateKind::Recurrent);
    // Host-RAM snapshots only: no GPU state slots or L2 host slabs are planned.
    assert_eq!(long.prefix_state.gpu_bytes_per_slot, 0);
    assert_eq!(long.prefix_state.l1_gpu_slots, 0);
    assert_eq!(long.prefix_state.l2_host_slots, 0);
    assert!(long.prefix_state.host_bytes_per_slot > 0);
    // 12 DSA layers x (ceil(8192/4)+2 pools + 4 tail rows) x 128 F16.
    assert_eq!(
        long.prefix_state.host_bytes_per_slot,
        12 * (2050 + 4) * 128 * 2
    );
    // A 61,440-token context fits its whole snapshot in ~45 MiB of host RAM.
    let huge = plan_at(61_440);
    assert!(huge.enable_prefix_cache);
    assert_eq!(huge.prefix_state.kind, PrefixStateKind::Recurrent);
    assert_eq!(
        huge.prefix_state.host_bytes_per_slot,
        12 * (15_360 + 2 + 4) * 128 * 2
    );
    assert!(huge.prefix_state.host_bytes_per_slot < 64 * 1024 * 1024);

    // Auto context resolves above 2048 on 4x32GB -> IndexPool state active.
    let auto = plan_at(0);
    assert!(auto.max_context > 2048);
    assert!(auto.enable_prefix_cache);
    assert_eq!(auto.prefix_state.kind, PrefixStateKind::Recurrent);

    // `--no-prefix-cache` keeps the state kind but turns prefix reuse off.
    let disabled = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            max_context: 8192,
            kv_codec: KvCodecKind::Fp16,
            enable_prefix_cache: false,
            ..EngineConfig::default()
        },
        &devices,
        &cfg,
    )
    .unwrap();
    assert!(!disabled.enable_prefix_cache);
    assert_eq!(disabled.prefix_state.kind, PrefixStateKind::Recurrent);
    assert_eq!(disabled.prefix_state.l1_gpu_slots, 0);

    // Pure-attention families keep their old state classification.
    assert!(!cfg.has_prefix_state_at(2048));
    assert!(cfg.has_prefix_state_at(2049));
    assert!(cfg.has_prefix_state_at(1_048_576));
}

/// Hy4.1 `--kv-codec fp8` is only valid with an active Host-KV tier (`--hicache-gb > 0`):
/// authoritative Host/L3 pages become FP8 E4M3 (378 KiB/block) while the GPU hot pool stays
/// FP16; at the same 24 GiB shared budget capacity doubles (33,288 -> 66,576 blocks).
#[test]
fn hy41_fp8_kv_requires_host_kv_and_doubles_host_capacity() {
    let cfg = hy41_cfg();
    let devices = full_mesh_v100s(4);
    let resolve = |kv_codec: KvCodecKind, hicache_cpu_gb: f32| {
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                tp_size: 4,
                max_context: 102_400,
                kv_codec,
                hicache_cpu_gb,
                ..EngineConfig::default()
            },
            &devices,
            &cfg,
        )
    };
    let err = resolve(KvCodecKind::Fp8E4m3, 0.0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--kv-codec fp8_e4m3"), "{err}");
    assert!(err.contains("--hicache-gb > 0"), "{err}");
    assert!(err.contains("FP16 GPU hot pool"), "{err}");

    let fp8 = resolve(KvCodecKind::Fp8E4m3, 24.0).unwrap();
    assert_eq!(fp8.kv_codec, KvCodecKind::Fp8E4m3);
    assert_eq!(fp8.host_kv.mode, crate::host_kv_budget::HostKvTierMode::UnifiedActiveSparse);
    assert_eq!(fp8.host_kv.total_virtual_blocks, 66_576);
    assert_eq!(fp8.host_kv.total_capacity_tokens, 1_065_216);
    assert_eq!(fp8.host_kv.l1_hot_virtual_blocks, crate::host_kv_budget::HY41_MAX_HOT_BLOCKS);
    assert_eq!(fp8.host_kv.active_host_bytes_per_rank, 24 * (1024 * 1024 * 1024));
    assert_eq!(fp8.enable_prefix_cache, true);

    let fp16 = resolve(KvCodecKind::Fp16, 24.0).unwrap();
    assert_eq!(fp16.host_kv.total_virtual_blocks, 33_288);
    assert_eq!(fp8.host_kv.total_virtual_blocks, 2 * fp16.host_kv.total_virtual_blocks);
}

/// Hy4.1 `--kv-codec hq8` (alias -> INT8 HQ8-like A: per-token int8 codes + 2 FP16 scales,
/// no WHT) requires an active Host-KV tier; GPU hot pool stays FP16. Capacities: 6 GiB ->
/// 16,529 blocks/264,464 tok; 24 GiB -> 66,117/1,057,872; 48 GiB -> 132,234/2,115,744.
#[test]
fn hy41_hq8_kv_requires_host_kv_and_uses_389760b_pages() {
    let cfg = hy41_cfg();
    let devices = full_mesh_v100s(4);
    let resolve = |kv_codec: KvCodecKind, hicache_cpu_gb: f32| {
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                tp_size: 4,
                max_context: 102_400,
                kv_codec,
                hicache_cpu_gb,
                ..EngineConfig::default()
            },
            &devices,
            &cfg,
        )
    };
    let err = resolve(KvCodecKind::Int8PerTokenHead, 0.0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("hq8|int8"), "{err}");
    assert!(err.contains("no WHT"), "{err}");
    assert!(err.contains("FP16 GPU hot pool"), "{err}");
    assert!(err.contains("--hicache-gb > 0"), "{err}");

    let hq8_24 = resolve(KvCodecKind::Int8PerTokenHead, 24.0).unwrap();
    assert_eq!(hq8_24.kv_codec, KvCodecKind::Int8PerTokenHead);
    // Health plan_summary / status label shows hq8 for the Hy41 HQ8-like A host pages.
    assert_eq!(hq8_24.kernels.kv_codec, "hq8");
    assert_eq!(hq8_24.host_kv.mode, crate::host_kv_budget::HostKvTierMode::UnifiedActiveSparse);
    assert_eq!(hq8_24.host_kv.total_virtual_blocks, 66_117);
    assert_eq!(hq8_24.host_kv.total_capacity_tokens, 1_057_872);
    assert_eq!(hq8_24.host_kv.l1_hot_virtual_blocks, crate::host_kv_budget::HY41_MAX_HOT_BLOCKS);
    assert_eq!(hq8_24.host_kv.active_host_bytes_per_rank, 24 * (1024 * 1024 * 1024));

    let hq8_48 = resolve(KvCodecKind::Int8PerTokenHead, 48.0).unwrap();
    assert_eq!(hq8_48.host_kv.total_virtual_blocks, 132_234);
    assert_eq!(hq8_48.host_kv.total_capacity_tokens, 2_115_744);

    // FP16 / FP8 capacities and labels unchanged.
    let fp16 = resolve(KvCodecKind::Fp16, 24.0).unwrap();
    assert_eq!(fp16.host_kv.total_virtual_blocks, 33_288);
    assert_eq!(fp16.kernels.kv_codec, "fp16");
    let fp8 = resolve(KvCodecKind::Fp8E4m3, 24.0).unwrap();
    assert_eq!(fp8.host_kv.total_virtual_blocks, 66_576);
    assert_eq!(fp8.kernels.kv_codec, "fp8_e4m3");
    assert_eq!(
        crate::config::KvCodecKind::parse_str("hq8").unwrap(),
        KvCodecKind::Int8PerTokenHead
    );
}
