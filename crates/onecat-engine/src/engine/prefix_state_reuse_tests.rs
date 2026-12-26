// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Prefix reuse for families whose per-sequence state lives outside the KV blocks: the same prompt
// must reach the same state with and without a prefix-cache hit, also with 0 snapshot slots.

use std::collections::HashMap;

use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, ModelFamily, PdRole, SM70ExecutionPlan};
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::host_kv_slab::SchedulerRebuildConfig;
use super::pd_api::build_pp_scheduler;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledStep, ScheduledWork};

const EOS: i32 = 63;
const ACTIVE_STATE_SLOTS: usize = 4;
const KV_BLOCKS: usize = 64;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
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

/// Hybrid GDN layout: three linear-attention layers per full-attention layer.
fn qwen4_gdn_cfg() -> ModelConfig {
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
            "shared_expert_intermediate_size": 512,
            "eos_token_id": 248044
        }
    }))
    .unwrap()
}

fn qwen2_dense_cfg() -> ModelConfig {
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

/// Hy4.1-flash: the M1.5 IndexPool above 2048 tokens keeps pooled keys + tail outside the KV
/// blocks, so a prefix hit above that limit must restore the host snapshot state.
fn hy41_flash_cfg() -> ModelConfig {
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

/// A resolved plan only supplies the scheduler sizes `build_pp_scheduler` reads.
fn pp_plan(pd_role: PdRole) -> SM70ExecutionPlan {
    let gib = 1024u64 * 1024 * 1024;
    let device = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * gib,
        free_vram_bytes: 31 * gib,
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    };
    let one_gpu = EngineConfig {
        tp_size: 1,
        ..EngineConfig::default()
    };
    let mut plan = SM70ExecutionPlan::resolve(&one_gpu, &[device], &qwen2_dense_cfg()).unwrap();
    plan.enable_prefix_cache = true;
    plan.pp_size = 2;
    plan.max_concurrency = ACTIVE_STATE_SLOTS;
    plan.scheduler.pd_role = pd_role;
    plan
}

fn single_node_scheduler_ctx(
    model_cfg: &ModelConfig,
    num_prefix_slots: usize,
    max_context: usize,
    has_gdn: bool,
) -> ContinuousScheduler {
    let cfg = SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: ACTIVE_STATE_SLOTS,
        prefill_chunk: 64,
        max_context,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        // Same derivation as `OnecatEngine::start_with_scheduler_config`.
        has_gdn,
        model_family: model_cfg.family,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        configured_mtp_steps: 0,
        uses_ngram_drafter: false,
        tp_size: 1,
        dcp_size: 1,
        eos_token_ids: vec![EOS],
        prefill_lane: None,
        scheduler_policy: Default::default(),
        l3_prefix: None,
    };
    cfg.build(
        KV_BLOCKS,
        ACTIVE_STATE_SLOTS,
        num_prefix_slots,
        (ACTIVE_STATE_SLOTS + 1) as i32,
        0,
        0,
        0,
        0,
    )
}

fn single_node_scheduler(model_cfg: &ModelConfig, num_prefix_slots: usize) -> ContinuousScheduler {
    single_node_scheduler_ctx(
        model_cfg,
        num_prefix_slots,
        4096,
        model_cfg.has_recurrent_prefix_state(),
    )
}

/// Stand-in for a model whose state is not stored in KV blocks (DeepSeek-V4.1 window ring and
/// compressor state, GDN, SConv): every state slot folds the tokens it has consumed, and the
/// sampled token is read from that state.
#[derive(Default)]
struct StatefulModel {
    slots: HashMap<i32, u64>,
    output_states: Vec<u64>,
}

impl StatefulModel {
    fn copy(&mut self, copies: &[(i32, i32)]) {
        for &(src, dst) in copies {
            let state = self.slots.get(&src).copied().unwrap_or_default();
            self.slots.insert(dst, state);
        }
    }

    fn forward(&mut self, step: &ScheduledStep) -> Vec<i32> {
        let input = &step.input;
        let num_seqs = input.num_seqs as usize;
        assert_eq!(step.seqs.len(), num_seqs);
        assert_eq!(input.state_slots.len(), num_seqs);
        assert_eq!(input.query_start_loc.len(), num_seqs + 1);
        for &slot in &input.reset_state_slots {
            self.slots.insert(slot, 0);
        }
        self.copy(&step.restore_gdn_copies);
        let mut sampled = Vec::with_capacity(num_seqs);
        for (i, seq) in step.seqs.iter().enumerate() {
            let start = input.query_start_loc[i] as usize;
            let end = input.query_start_loc[i + 1] as usize;
            let state = self.slots.entry(input.state_slots[i]).or_default();
            for &tok in &input.token_ids[start..end] {
                *state = state.wrapping_mul(1_000_003).wrapping_add(tok as u64 + 1);
            }
            if seq.produces_output {
                self.output_states.push(*state);
            }
            sampled.push((*state % 50) as i32 + 1);
        }
        self.copy(&step.save_gdn_copies);
        sampled
    }
}

struct RunResult {
    token: i32,
    cached_tokens: usize,
    state: u64,
}

fn run_request(
    sched: &mut ContinuousScheduler,
    model: &mut StatefulModel,
    id: u64,
    prompt: &[i32],
    tok: &Tokenizer,
) -> RunResult {
    let (tx, mut rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt.to_vec(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    let states_before = model.output_states.len();
    while let Some(work) = sched.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("only standard steps are expected without speculative decoding");
        };
        let sampled = model.forward(&step);
        sched.commit_step(&step, &sampled, tok);
    }
    let out = rx.try_recv().expect("request must emit its first token");
    assert_eq!(model.output_states.len(), states_before + 1);
    RunResult {
        token: out.token_id,
        cached_tokens: out.cached_tokens,
        state: model.output_states[states_before],
    }
}

fn prompt() -> Vec<i32> {
    (0..70).map(|i| ((i * 7) % 59) + 1).collect()
}

/// Runs the same prompt twice; the second run is where a prefix hit can happen.
fn assert_repeat_matches_cold(mut sched: ContinuousScheduler, label: &str) -> usize {
    let tok = dummy_tokenizer();
    let mut model = StatefulModel::default();
    let cold = run_request(&mut sched, &mut model, 1, &prompt(), &tok);
    assert_eq!(cold.cached_tokens, 0, "{label}: first run is cold");
    let repeat = run_request(&mut sched, &mut model, 2, &prompt(), &tok);
    assert_eq!(
        repeat.state, cold.state,
        "{label}: a prefix hit with {} cached tokens skipped state the KV blocks do not carry",
        repeat.cached_tokens
    );
    assert_eq!(
        repeat.token, cold.token,
        "{label}: same prompt, same greedy token"
    );
    repeat.cached_tokens
}

#[test]
fn single_node_zero_state_slots_disables_prefix_reuse() {
    let dsv41 = deepseek_v41_cfg();
    assert_eq!(dsv41.family, ModelFamily::DeepseekV41);
    let sched = single_node_scheduler(&dsv41, 0);
    let prefix_reuse = sched.prefix_reuse_enabled();
    let cached = assert_repeat_matches_cold(sched, "single node, 0 slots");
    assert_eq!(cached, 0);
    assert!(!prefix_reuse);
}

#[test]
fn single_node_state_slots_keep_prefix_reuse_with_restore() {
    let sched = single_node_scheduler(&deepseek_v41_cfg(), 4);
    assert!(sched.prefix_reuse_enabled());
    let cached = assert_repeat_matches_cold(sched, "single node, 4 slots");
    assert!(cached > 0, "the repeat must hit the prefix cache");
}

#[test]
fn pipeline_zero_state_slots_disables_prefix_reuse() {
    let mut plan = pp_plan(PdRole::Colocated);
    let sched = build_pp_scheduler(
        &deepseek_v41_cfg(),
        &mut plan,
        KV_BLOCKS,
        ACTIVE_STATE_SLOTS,
        0,
        &[EOS],
    );
    let cached = assert_repeat_matches_cold(sched, "pipeline, 0 slots");
    assert_eq!(cached, 0);
    assert!(!plan.enable_prefix_cache);
}

#[test]
fn pd_decode_local_prefill_does_not_reuse_prefix_without_state() {
    let mut plan = pp_plan(PdRole::Decode);
    let sched = build_pp_scheduler(
        &deepseek_v41_cfg(),
        &mut plan,
        KV_BLOCKS,
        ACTIVE_STATE_SLOTS,
        0,
        &[EOS],
    );
    let cached = assert_repeat_matches_cold(sched, "PD decode, local prefill");
    assert_eq!(cached, 0);
    // Decode keeps the radix cache for imported KV; only a local prefill must start at 0.
    assert!(plan.enable_prefix_cache);
}

/// Hy4.1 above the 2048-token IndexPool limit: the engine must build the hybrid prefix cache and
/// restore the pooled-key/tail state snapshot on a prefix hit so the repeated prompt reaches the
/// same state as a cold prefill.
#[test]
fn hy41_long_context_state_slots_keep_prefix_reuse_with_restore() {
    let cfg = hy41_flash_cfg();
    assert!(cfg.has_prefix_state_at(4096));
    assert!(!cfg.has_prefix_state_at(2048));
    let sched = single_node_scheduler_ctx(&cfg, 8, 4096, cfg.has_prefix_state_at(4096));
    assert!(sched.prefix_reuse_enabled());
    let cached = assert_repeat_matches_cold(sched, "hy41 >2048, 8 slots");
    // Replay boundary for the 70-token prompt at block_size 16: state saved at token 64.
    assert_eq!(
        cached, 64,
        "long-context repeat must hit the saved state checkpoint"
    );
}

/// Hy4.1 above 2048 with zero host snapshot slots must not reuse a prefix (the state could not
/// be restored) and must still recompute the cold result.
#[test]
fn hy41_long_context_zero_state_slots_disables_prefix_reuse() {
    let cfg = hy41_flash_cfg();
    let sched = single_node_scheduler_ctx(&cfg, 0, 4096, cfg.has_prefix_state_at(4096));
    assert!(!sched.prefix_reuse_enabled());
    let cached = assert_repeat_matches_cold(sched, "hy41 >2048, 0 slots");
    assert_eq!(cached, 0);
}

/// Hy4.1 at or below the 2048-token IndexPool limit keeps the pure-attention radix path: prefix
/// reuse needs no state snapshot slots and resets the ephemeral per-step state like any other
/// pure-attention family.
#[test]
fn hy41_short_context_prefix_reuse_needs_no_state_slots() {
    let cfg = hy41_flash_cfg();
    assert!(!cfg.has_prefix_state_at(2048));
    let mut sched = single_node_scheduler_ctx(&cfg, 0, 2048, cfg.has_prefix_state_at(2048));
    assert!(sched.prefix_reuse_enabled());
    // The pure-attention path has no persistent state to restore (the model's ephemeral state
    // is reset per request), so only the KV prefix hit is checked here.
    let tok = dummy_tokenizer();
    let mut model = StatefulModel::default();
    let cold = run_request(&mut sched, &mut model, 1, &prompt(), &tok);
    assert_eq!(cold.cached_tokens, 0);
    let repeat = run_request(&mut sched, &mut model, 2, &prompt(), &tok);
    assert_eq!(repeat.cached_tokens, 64);
}

/// What a node reports and pins at startup when prefix reuse depends on state snapshot slots.
mod startup_gates {
    use onecat_plan::{PrefixStateBudget, PrefixStateKind};

    use super::super::host_kv_slab::{prefix_state_restore_note, rank_hicache_slab_enabled};
    use super::super::host_state_slab::rank_state_slab_enabled;
    use super::*;

    const STATE_BYTES: usize = 1024;

    #[test]
    fn zero_state_slots_are_reported_in_a_startup_note() {
        let dsv41 = deepseek_v41_cfg();
        let colocated = pp_plan(PdRole::Colocated);
        let note = prefix_state_restore_note(&dsv41, &colocated, 0)
            .expect("0 snapshot slots with the prefix cache requested must be reported");
        assert!(note.starts_with("Prefix cache is off for "), "{note}");
        assert!(prefix_state_restore_note(&dsv41, &colocated, 4).is_none());
        // A PD decode node resolves 0 slots by design and keeps its radix cache.
        assert!(prefix_state_restore_note(&dsv41, &pp_plan(PdRole::Decode), 0).is_none());
        // GDN models already report 0 slots in the tight-capacity warning.
        assert!(prefix_state_restore_note(&qwen4_gdn_cfg(), &colocated, 0).is_none());
        // Pure attention has no state to restore.
        assert!(prefix_state_restore_note(&qwen2_dense_cfg(), &colocated, 0).is_none());
        let mut cache_off = pp_plan(PdRole::Colocated);
        cache_off.enable_prefix_cache = false;
        assert!(prefix_state_restore_note(&dsv41, &cache_off, 0).is_none());
    }

    fn l2_plan() -> SM70ExecutionPlan {
        let mut plan = pp_plan(PdRole::Colocated);
        plan.hicache_cpu_gb = 1.0;
        plan.prefix_state = PrefixStateBudget {
            kind: PrefixStateKind::Recurrent,
            host_bytes_per_slot: STATE_BYTES as u64,
            l2_host_slots: 8,
            l2_host_bytes_per_rank: 8 * STATE_BYTES as u64,
            ..PrefixStateBudget::default()
        };
        plan
    }

    #[test]
    fn zero_state_slots_pin_no_l2_host_slabs() {
        let plan = l2_plan();
        let dsv41 = deepseek_v41_cfg();
        assert!(!rank_hicache_slab_enabled(&plan, &dsv41, 0, STATE_BYTES));
        assert!(!rank_state_slab_enabled(&plan, &dsv41, 0, STATE_BYTES));
        assert!(rank_hicache_slab_enabled(&plan, &dsv41, 4, STATE_BYTES));
        assert!(rank_state_slab_enabled(&plan, &dsv41, 4, STATE_BYTES));
        // A HiCache block could not carry state the runner cannot offload.
        assert!(!rank_hicache_slab_enabled(&plan, &dsv41, 4, 0));
        assert!(!rank_state_slab_enabled(&plan, &dsv41, 4, 0));
        // Pure attention needs no state slots for the HiCache and has no state slab.
        let dense = qwen2_dense_cfg();
        assert!(rank_hicache_slab_enabled(&plan, &dense, 0, 0));
        assert!(!rank_state_slab_enabled(&plan, &dense, 0, 0));
    }
}


mod l3_tests;
