// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Persistent SSD L3 prefix cache: scheduler-side tier management, save planning and
// commit/abort hooks. Admission/restore planning lives in `prefix.rs`; worker I/O in
// `engine/l3_prefix.rs`.

use onecat_kv::{
    CheckpointTier, HybridStateKind, L3ChainState, L3DiskCache, L3LoadPlan, L3PrefixMetrics,
    L3SavePlan, L3WriteRequest,
};

use crate::engine::l3_prefix::L3PlanConfig;
use crate::request::VisionImageInput;

use super::ContinuousScheduler;
use super::prefix::AdmittedPrefixPlan;

impl ContinuousScheduler {
    /// Enables the persistent SSD L3 prefix tier on this scheduler (entries are recovered from
    /// `cfg.store.root`). A failed open logs an error and leaves L3 disabled.
    pub(crate) fn with_l3_prefix(mut self, cfg: L3PlanConfig) -> Self {
        match L3DiskCache::open(cfg.store.clone()) {
            Ok(disk) => {
                self.l3_cfg = Some(cfg);
                self.l3_disk = Some(disk);
            }
            Err(e) => {
                tracing::error!(
                    dir = %cfg.root().display(),
                    error = %e,
                    "failed to open persistent SSD L3 prefix cache; L3 disabled"
                );
            }
        }
        self
    }

    /// Runtime L3 telemetry (`None` when the disk tier is disabled).
    #[inline]
    pub fn l3_metrics(&self) -> Option<L3PrefixMetrics> {
        self.l3_disk.as_ref().map(|d| d.metrics())
    }

    /// Reserves L3 space and builds the worker save plan for one Endpoint checkpoint. Returns
    /// `None` when L3 is disabled, the entry is already cached, or the 64 GiB budget has no room
    /// (the in-memory/L1 checkpoint still works; only SSD persistence is skipped).
    pub(super) fn plan_l3_save(
        &mut self,
        hash: u64,
        token_count: usize,
        state_slot: i32,
        blocks: &[i32],
        chain_states: Vec<L3ChainState>,
    ) -> Option<L3SavePlan> {
        let cfg = self.l3_cfg.clone()?;
        let bs = self.kv_pool.block_size();
        if bs == 0 || token_count == 0 || !token_count.is_multiple_of(bs) {
            return None;
        }
        let n_blocks = token_count / bs;
        if n_blocks == 0 || blocks.len() < n_blocks {
            return None;
        }
        let disk = self.l3_disk.as_mut()?;
        let req = L3WriteRequest {
            hash,
            token_count,
            n_blocks,
            state_bytes_est: cfg.state_bytes_est(token_count),
            require_state: true,
        };
        let res = disk.begin_write(&req)?;
        if res.already_cached {
            return None;
        }
        Some(L3SavePlan {
            hash,
            token_count,
            n_blocks,
            state_slot,
            kv_shared: cfg.store.kv_shared,
            state_shared: cfg.store.state_shared,
            blocks: blocks[..n_blocks].to_vec(),
            chain_states,
        })
    }

    /// Queues a staged L3 save for asynchronous commit and commits any entries whose background
    /// writers have finished. Workers copy data off the GPU/TTFT path and write the SSD files in
    /// a background thread; `drain_pending_l3_commits` (called on admissions and commits) moves
    /// ready entries into the L3 index. Saves whose files are already complete (tests / prior
    /// synchronous writers) commit immediately.
    pub(super) fn commit_l3_saves(&mut self, saves: &[L3SavePlan]) {
        if saves.is_empty() {
            return;
        }
        for plan in saves {
            if !self.pending_l3_commits.contains(&plan.hash) {
                self.pending_l3_commits.push(plan.hash);
            }
        }
        self.drain_pending_l3_commits();
    }

    /// Commits pending asynchronous L3 entries whose background writer finished (presence of
    /// the final `sum.r0` file is the completion marker). Never blocks on disk I/O.
    pub(crate) fn drain_pending_l3_commits(&mut self) {
        if self.pending_l3_commits.is_empty() {
            return;
        }
        let Some(cfg) = self.l3_cfg.clone() else {
            self.pending_l3_commits.clear();
            return;
        };
        let mut still = Vec::new();
        for hash in std::mem::take(&mut self.pending_l3_commits) {
            let tmp = onecat_kv::l3_tmp_dir(cfg.root(), hash);
            if !tmp.is_dir() {
                // Writer failed and removed its staging dir; release the reservation.
                if let Some(ref mut disk) = self.l3_disk {
                    disk.abort_write(hash);
                }
                continue;
            }
            let ranks = if cfg.store.kv_shared { 1 } else { cfg.store.n_ranks };
            let ready = (0..ranks)
                .all(|r| onecat_kv::l3_sum_rank_path(&tmp, r).is_file());
            if !ready {
                still.push(hash);
                continue;
            }
            let committed = self
                .l3_disk
                .as_mut()
                .and_then(|disk| disk.commit_write(hash));
            if committed.is_none() {
                tracing::warn!(
                    hash = format!("{hash:016x}"),
                    "async L3 prefix save could not be committed (incomplete/failed worker data)"
                );
            }
        }
        self.pending_l3_commits = still;
    }

    /// Aborts staged L3 entries for an aborted/cancelled step.
    pub(super) fn abort_l3_saves(&mut self, saves: &[L3SavePlan]) {
        if let Some(disk) = self.l3_disk.as_mut() {
            for plan in saves {
                disk.abort_write(plan.hash);
                self.pending_l3_commits.retain(|&h| h != plan.hash);
            }
        }
    }

    /// Persistent SSD L3 admission: when an on-disk entry covers a longer prefix than the
    /// resident L1 hybrid checkpoint, validate every payload byte (clean lost-prefix fallback on
    /// corruption) and plan the KV-block + IndexPool-state restore into L1/runner slots.
    pub(super) fn try_l3_admission(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
        l1_matched_blocks: usize,
        split_boundaries: &[usize],
    ) -> Option<AdmittedPrefixPlan> {
        let bs = self.kv_pool.block_size();
        if self.l3_disk.is_none() || self.l3_cfg.is_none() {
            return None;
        }
        self.drain_pending_l3_commits();
        let keys = self.with_admission_keys(prompt_tokens, images, tenant, |k| k.to_vec());
        if keys.is_empty() {
            return None;
        }
        let cand = {
            let disk = self.l3_disk.as_mut()?;
            match disk.lookup_candidate(&keys, keys.len()) {
                Some((b, h)) if b > l1_matched_blocks => Some((b, h)),
                Some(_) => None,
                None => {
                    disk.note_miss();
                    None
                }
            }
        };
        let Some((l3_blocks, l3_hash)) = cand else {
            return None;
        };
        let resolved = self
            .l3_disk
            .as_mut()
            .and_then(|d| d.validate(l3_hash).ok())?;
        let state_bytes = resolved.meta.state_bytes;
        if state_bytes == 0
            || resolved.meta.n_blocks != l3_blocks as u64
            || resolved.meta.token_count != (l3_blocks * bs) as u64
        {
            if let Some(ref mut disk) = self.l3_disk {
                if resolved.chain {
                    disk.remove_entry(resolved.entry_hash);
                } else {
                    disk.remove_entry(l3_hash);
                }
            }
            return None;
        }
        let dst_slot_opt = self
            .hybrid_cache
            .as_mut()
            .and_then(|hc| hc.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint));
        let Some(dst_slot) = dst_slot_opt else {
            return None;
        };
        self.sync_state_unit_evictions(true);
        let restore = self
            .kv_pool
            .register_sequence_with_l3_prefix_for_lora(
                seq_id,
                &keys[..l3_blocks],
                prompt_tokens.len(),
                l3_blocks,
                tenant,
            );
        match restore {
            Ok((m, load_blocks)) if m.cached_blocks == l3_blocks && m.cached_tokens > 0 => {
                let (targets, periodic, splits) = self.plan_hybrid_checkpoints_for_prompt(
                    prompt_tokens,
                    bs,
                    m.cached_tokens,
                    split_boundaries,
                );
                if let Some(ref mut hc) = self.hybrid_cache {
                    hc.insert_checkpoint_with_meta(
                        l3_hash,
                        m.cached_tokens,
                        HybridStateKind::GdnSlot(dst_slot),
                        CheckpointTier::Endpoint,
                        false,
                        m.cached_tokens,
                    );
                    hc.pin(l3_hash);
                }
                self.kv_pool.attach_state_anchor(l3_hash);
                self.sync_state_unit_evictions(true);
                self.prefix_cache_hits += 1;
                self.prefix_cache_hit_tokens += m.cached_tokens as u64;
                tracing::info!(
                    hash = format!("{l3_hash:016x}"),
                    entry_hash = format!("{:016x}", resolved.entry_hash),
                    cached_tokens = m.cached_tokens,
                    loaded_blocks = load_blocks.len(),
                    state_bytes,
                    chain = resolved.chain,
                    "L3 prefix hit"
                );
                let l3_load = L3LoadPlan {
                    hash: l3_hash,
                    token_count: m.cached_tokens,
                    n_blocks: l3_blocks,
                    state_slot: dst_slot,
                    state_bytes: state_bytes as usize,
                    kv_shared: resolved.meta.kv_shared,
                    state_shared: resolved.meta.state_shared,
                    blocks: load_blocks,
                    root: resolved.root.clone(),
                    entry_hash: resolved.entry_hash,
                    state_path: resolved.state_path.clone(),
                    state_offset: resolved.state_offset,
                };
                // Pin the parent entry until the rank workers finish the restore step so a
                // same-step eviction cannot remove files that execute_l3_loads is about to read.
                if let Some(ref mut disk) = self.l3_disk {
                    if !disk.pin(resolved.entry_hash) {
                        tracing::warn!(
                            hash = format!("{l3_hash:016x}"),
                            "L3 entry vanished before restore; falling back"
                        );
                        self.recycle_gdn_slot_safe(dst_slot);
                        self.kv_pool.free_sequence(seq_id);
                        return None;
                    }
                }
                return Some(AdmittedPrefixPlan {
                    cached_tokens: m.cached_tokens,
                    needs_gdn_reset: false,
                    pending_gdn_restore: Some((dst_slot, l3_hash)),
                    checkpoint_targets: targets,
                    periodic_checkpoints: periodic,
                    split_checkpoints: splits,
                    l3_load: Some(l3_load),
                });
            }
            Ok(_) => {
                self.kv_pool.free_sequence(seq_id);
                self.recycle_gdn_slot_safe(dst_slot);
            }
            Err(e) => {
                tracing::warn!(
                    hash = format!("{l3_hash:016x}"),
                    error = %e,
                    "L3 prefix hit could not allocate L1 blocks; falling back to cold prefill"
                );
                self.recycle_gdn_slot_safe(dst_slot);
            }
        }
        None
    }
}
