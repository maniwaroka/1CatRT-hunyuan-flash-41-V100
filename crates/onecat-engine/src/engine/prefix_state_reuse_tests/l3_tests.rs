// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Persistent SSD L3 prefix cache: admission restore + Endpoint save + corruption fallback
// (shared-replica v2 dedup and legacy per-rank backward compatibility).

use super::*;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_kv::{
    L3DiskCache, L3RankSum, L3StoreConfig, L3WriteRequest, PrefixKey, l3_entry_bytes,
    l3_kv_rank_path, l3_state_rank_path, l3_tmp_dir, write_rank_sum, xxh64,
};

static L3_TEST_ID: AtomicU64 = AtomicU64::new(1);
const L3_KV_BLOCK_BYTES: usize = 64;
const L3_STATE_BYTES: usize = 10;

struct L3Temp(PathBuf);
impl L3Temp {
    fn new(tag: &str) -> Self {
        let id = L3_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("onecat-l3-sched-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for L3Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn l3_plan_cfg(root: &Path) -> crate::engine::l3_prefix::L3PlanConfig {
    crate::engine::l3_prefix::L3PlanConfig {
        store: L3StoreConfig {
            root: root.to_path_buf(),
            max_bytes: 1 << 20,
            block_size: 16,
            kv_block_bytes: L3_KV_BLOCK_BYTES,
            n_ranks: 1,
            model_fp: 0x55AA_1234,
            kv_shared: false,
            state_shared: false,
        },
        max_context: 4096,
        state_max_bytes: 1024,
    }
}

/// Shared-replica config for a 4-rank TP group (Hy4.1 KV+state rank-identical).
fn l3_plan_cfg_shared(root: &Path) -> crate::engine::l3_prefix::L3PlanConfig {
    let mut cfg = l3_plan_cfg(root);
    cfg.store.n_ranks = 4;
    cfg.store.kv_shared = true;
    cfg.store.state_shared = true;
    cfg
}

fn single_node_scheduler_l3(
    model_cfg: &ModelConfig,
    num_prefix_slots: usize,
    l3: Option<crate::engine::l3_prefix::L3PlanConfig>,
) -> ContinuousScheduler {
    let cfg = SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: ACTIVE_STATE_SLOTS,
        prefill_chunk: 64,
        max_context: 4096,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        has_gdn: model_cfg.has_prefix_state_at(4096),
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
        l3_prefix: l3,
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

/// Writes one rank's staging files (KV blocks + state blob + sum) as a worker would.
fn write_l3_staged(root: &Path, hash: u64, n_blocks: usize, state: &[u8]) -> (u64, u64) {
    let dir = l3_tmp_dir(root, hash);
    fs::create_dir_all(&dir).unwrap();
    let mut kv = Vec::with_capacity(n_blocks * L3_KV_BLOCK_BYTES);
    for b in 0..n_blocks {
        kv.extend(std::iter::repeat_n((hash as u8).wrapping_add(b as u8), L3_KV_BLOCK_BYTES));
    }
    fs::write(l3_kv_rank_path(&dir, 0), &kv).unwrap();
    fs::write(l3_state_rank_path(&dir, 0), state).unwrap();
    let sum = L3RankSum {
        kv_len: kv.len() as u64,
        kv_hash: xxh64(&kv, 0),
        state_len: state.len() as u64,
        state_hash: xxh64(state, 0),
    };
    write_rank_sum(&dir, 0, &sum).unwrap();
    (sum.kv_hash, sum.state_hash)
}

/// Pre-populates a committed L3 entry for the first `blocks` blocks of `prompt`.
fn prepopulate_l3_entry(root: &Path, prompt: &[i32], blocks: usize) -> u64 {
    prepopulate_l3_entry_cfg(root, &l3_plan_cfg(root), prompt, blocks)
}

fn prepopulate_l3_entry_cfg(
    root: &Path,
    cfg: &crate::engine::l3_prefix::L3PlanConfig,
    prompt: &[i32],
    blocks: usize,
) -> u64 {
    let key = PrefixKey::from_tokens(&prompt[..blocks * 16], 16);
    let hash = key.as_slice()[blocks - 1];
    let mut disk = L3DiskCache::open(cfg.store.clone()).unwrap();
    let req = L3WriteRequest {
        hash,
        token_count: blocks * 16,
        n_blocks: blocks,
        state_bytes_est: 64,
        require_state: true,
    };
    let res = disk.begin_write(&req).unwrap();
    assert!(!res.already_cached);
    write_l3_staged(root, hash, blocks, &[0xAB; L3_STATE_BYTES]);
    let meta = disk.commit_write(hash).unwrap();
    assert_eq!(meta.token_count, (blocks * 16) as u64);
    assert_eq!(disk.metrics().entries, 1);
    drop(disk);
    hash
}

#[test]
fn l3_admission_hit_restores_prefix_and_plans_endpoint_save() {
    let tmp = L3Temp::new("hit");
    let prompt = prompt();
    let cfg = l3_plan_cfg(tmp.path());
    let entry32 = prepopulate_l3_entry(tmp.path(), &prompt, 2);
    let mut sched = single_node_scheduler_l3(&hy41_flash_cfg(), 4, Some(cfg.clone()));
    let tok = dummy_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: prompt.clone(),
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
    // First prefill step: restored at 32 tokens (2 blocks), chunk to replay boundary 64.
    let ScheduledWork::Standard(step1) = sched.schedule_next().unwrap() else {
        panic!("standard step expected");
    };
    assert_eq!(step1.input.positions[0], 32, "cached prefix tokens from L3");
    assert_eq!(step1.l3_loads.len(), 1, "L3 load plan attached to first step");
    let load = &step1.l3_loads[0];
    assert_eq!(load.hash, entry32);
    assert_eq!(load.token_count, 32);
    assert_eq!(load.n_blocks, 2);
    assert_eq!(load.state_bytes, L3_STATE_BYTES);
    assert_eq!(load.blocks.len(), 2);
    assert_eq!(load.blocks.iter().map(|&(l, _)| l).collect::<Vec<_>>(), vec![0, 1]);
    assert!(load.blocks.iter().all(|&(_, p)| p >= 0));
    assert_eq!(step1.restore_gdn_copies.len(), 1);
    assert_eq!(step1.restore_gdn_copies[0].0, load.state_slot);
    // Endpoint save planned at replay boundary 64 (4 blocks); commit succeeds once the worker
    // staging files exist.
    assert_eq!(step1.l3_saves.len(), 1);
    let save = step1.l3_saves[0].clone();
    let key64 = PrefixKey::from_tokens(&prompt[..64], 16);
    let hash64 = key64.as_slice()[3];
    assert_eq!(save.hash, hash64);
    assert_eq!(save.token_count, 64);
    assert_eq!(save.n_blocks, 4);
    assert_eq!(save.blocks.len(), 4);
    write_l3_staged(tmp.path(), save.hash, save.n_blocks, &[0xCD; L3_STATE_BYTES]);
    let mut model = StatefulModel::default();
    // Step 1 consumes the restored prefix; model.forward is a no-op on L3 payloads but advances
    // the scheduler state machine (it also applies the runner-state copy contract).
    let sampled = model.forward(&step1);
    sched.commit_step(&step1, &sampled, &tok);
    // Second prefill step: the 6-token suffix finishing the prompt.
    let ScheduledWork::Standard(step2) = sched.schedule_next().unwrap() else {
        panic!("standard step expected");
    };
    assert_eq!(step2.input.positions[0], 64);
    assert!(step2.l3_loads.is_empty());
    let sampled2 = model.forward(&step2);
    sched.commit_step(&step2, &sampled2, &tok);
    let out = rx.try_recv().expect("request finishes with one token");
    assert_eq!(out.cached_tokens, 32, "usage reports the L3-restored prefix");
    let m = sched.l3_metrics().unwrap();
    assert_eq!((m.hits, m.writes, m.entries), (1u64, 1u64, 2usize));
    assert_eq!(m.bytes_used, entry_bytes_2() + l3_entry_bytes(4, L3_KV_BLOCK_BYTES as u64, 1, L3_STATE_BYTES as u64));

    // Restart recovery: a fresh cache instance sees both entries and validates the new one.
    drop(sched);
    let mut disk = L3DiskCache::open(cfg.store).unwrap();
    assert_eq!(disk.entries_len(), 2);
    assert_eq!(disk.used_bytes(), m.bytes_used);
    let resolved = disk.validate(hash64).unwrap();
    assert_eq!(resolved.meta.token_count, 64u64);
    assert_eq!(resolved.meta.state_bytes, L3_STATE_BYTES as u64);
}

fn entry_bytes_2() -> u64 {
    l3_entry_bytes(2, L3_KV_BLOCK_BYTES as u64, 1, L3_STATE_BYTES as u64)
}

#[test]
fn l3_corrupt_entry_falls_back_to_cold_prefill() {
    let tmp = L3Temp::new("corrupt");
    let prompt = prompt();
    let cfg = l3_plan_cfg(tmp.path());
    let entry = prepopulate_l3_entry(tmp.path(), &prompt, 2);
    // Corrupt one KV byte on disk.
    let kv_path = l3_kv_rank_path(&onecat_kv::l3_entry_dir(tmp.path(), entry), 0);
    let mut data = fs::read(&kv_path).unwrap();
    data[7] ^= 0x5A;
    fs::write(&kv_path, &data).unwrap();

    let mut sched = single_node_scheduler_l3(&hy41_flash_cfg(), 4, Some(cfg));
    let (tx, _rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 7,
        prompt_tokens: prompt.clone(),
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
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("standard step expected");
    };
    // Validation failed at admission -> clean cold prefill from position 0, no L3 loads, entry
    // removed from both disk and index.
    assert_eq!(step.input.positions[0], 0);
    assert!(step.l3_loads.is_empty());
    assert!(step.restore_gdn_copies.is_empty());
    assert!(!onecat_kv::l3_entry_dir(tmp.path(), entry).exists());
    let m = sched.l3_metrics().unwrap();
    assert_eq!(m.validate_failures, 1);
    assert_eq!(m.entries, 0);
}

#[test]
fn l3_shared_replica_entry_hits_plan_shared_load_and_save() {
    let tmp = L3Temp::new("shared");
    let prompt = prompt();
    let cfg = l3_plan_cfg_shared(tmp.path());
    let entry32 = prepopulate_l3_entry_cfg(tmp.path(), &cfg, &prompt, 2);
    // Shared v2 entry: one KV/state/sum copy for 4 TP ranks.
    let dir32 = onecat_kv::l3_entry_dir(tmp.path(), entry32);
    let mut files: Vec<String> = fs::read_dir(&dir32)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert_eq!(files, vec!["kv.r0.bin", "meta", "state.r0.bin", "sum.r0"]);
    let shared_entry_bytes = |n_blocks: usize, state_bytes: usize| {
        onecat_kv::l3_entry_bytes_for(
            n_blocks as u64,
            L3_KV_BLOCK_BYTES as u64,
            4,
            state_bytes as u64,
            true,
            true,
        )
    };
    assert_eq!(
        shared_entry_bytes(2, L3_STATE_BYTES),
        160 + 2 * L3_KV_BLOCK_BYTES as u64 + L3_STATE_BYTES as u64 + 48
    );

    let mut sched = single_node_scheduler_l3(&hy41_flash_cfg(), 4, Some(cfg.clone()));
    let tok = dummy_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: prompt.clone(),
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
    let ScheduledWork::Standard(step1) = sched.schedule_next().unwrap() else {
        panic!("standard step expected");
    };
    assert_eq!(step1.input.positions[0], 32);
    assert_eq!(step1.l3_loads.len(), 1);
    let load = &step1.l3_loads[0];
    assert!(load.kv_shared && load.state_shared, "legacy/shared flags propagate to load plan");
    assert_eq!(step1.l3_saves.len(), 1);
    let save = step1.l3_saves[0].clone();
    assert!(save.kv_shared && save.state_shared, "shared flags propagate to save plan");
    assert_eq!(save.token_count, 64);
    // Simulate the shared worker: only rank 0 stages kv.r0/state.r0/sum.r0.
    write_l3_staged(tmp.path(), save.hash, save.n_blocks, &[0xCD; L3_STATE_BYTES]);
    let mut model = StatefulModel::default();
    let sampled = model.forward(&step1);
    sched.commit_step(&step1, &sampled, &tok);
    let ScheduledWork::Standard(step2) = sched.schedule_next().unwrap() else {
        panic!("standard step expected");
    };
    assert_eq!(step2.input.positions[0], 64);
    let sampled2 = model.forward(&step2);
    sched.commit_step(&step2, &sampled2, &tok);
    let out = rx.try_recv().expect("request finishes with one token");
    assert_eq!(out.cached_tokens, 32);
    let m = sched.l3_metrics().unwrap();
    assert_eq!((m.hits, m.writes, m.entries), (1u64, 1u64, 2usize));
    assert_eq!(m.read_bytes, (2 * L3_KV_BLOCK_BYTES + L3_STATE_BYTES) as u64);
    let e2 = shared_entry_bytes(4, L3_STATE_BYTES);
    assert_eq!(m.write_bytes, e2);
    assert_eq!(m.bytes_used, shared_entry_bytes(2, L3_STATE_BYTES) + e2);
    let save_dir = onecat_kv::l3_entry_dir(tmp.path(), save.hash);
    let mut sfiles: Vec<String> = fs::read_dir(&save_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    sfiles.sort();
    assert_eq!(sfiles, vec!["kv.r0.bin", "meta", "state.r0.bin", "sum.r0"]);
    // Restart recovery: both shared entries validate from one stored copy each.
    drop(sched);
    let mut disk = L3DiskCache::open(cfg.store).unwrap();
    assert_eq!(disk.entries_len(), 2);
    assert_eq!(disk.used_bytes(), m.bytes_used);
    let r = disk.validate(save.hash).unwrap();
    assert!(r.meta.kv_shared && r.meta.state_shared);
    assert_eq!(r.meta.token_count, 64);
}
