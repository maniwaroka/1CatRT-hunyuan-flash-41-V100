// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Tencent Hy4.1-flash (`hy_v4_flash`) M1 text-only TP4 eager runner.
//
// M1 scope: text-only eager forward on 4x V100 (TP4, PP1, no CUDA graph, FP16 KV latent cache,
// no vision and no DFly2.1 drafter). Weights come from the TP4-sharded `.1cw` pack with dense
// F16 projections (column/row parallel) and NVFP4 raw routed experts; Engram rows stay in the
// read-only `engram.int8.bin` sidecar and are hashed/gathered on the host.

mod attention;
mod buffers;
mod dfly;
mod engram;
mod engram_fwd;
mod forward;
mod indexer;
mod l3_state;
mod moe;
mod mrope;
mod prefix_state;
mod runner;
mod tiered_kv;
mod types;
mod vision;
mod weights;
mod weights_dense;

use anyhow::{Result, bail};
use onecat_ops::Session;
use onecat_plan::{AccelerationProfile, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use self::buffers::{Hy41Buffers, StepMeta};
use self::engram::EngramHost;
use self::prefix_state::{
    Hy41IndexerPrefixCache, configured_prefix_snapshot_slots, prefix_snapshot_limit_bytes,
};
use self::types::{Hy41Dims, IndexerState};
use self::weights::Hy41Weights;

pub use self::types::HY41_DSA_LAYERS;

/// Hy4.1-flash M1 text-only rank runner (TP4, eager).
pub struct Hy41FlashRank {
    // Keep the WeightArena alive for the lifetime of all bound device pointers.
    _arena: WeightArena,
    #[allow(dead_code)]
    rank: usize,
    tp_size: usize,
    dims: Hy41Dims,
    weights: Hy41Weights,
    engram_host: Option<EngramHost>,
    bufs: Hy41Buffers,
    step_meta: StepMeta,
    /// Per-state-slot rolling 3-token history for exact Engram 3-gram hashing across steps.
    engram_hist: Vec<[i32; 3]>,
    /// Persistent M1.5 IndexPool host state per sequence bank; empty when `max_context <= 2048`
    /// (M1 path unchanged). Device pooled/tail rows live in `bufs.indexer` with the same bank
    /// layout `[bank][DSA layer][...]`.
    indexer_banks: Vec<IndexerState>,
    /// Reverse map engine active-state slot -> IndexPool bank (`-1` = unmapped).
    indexer_slot_banks: Vec<i32>,
    /// Stable owning request ID of each IndexPool bank (`None` = free). Request IDs survive
    /// DFly GDN-slot rotation and are reconciled against the engine's active request list.
    indexer_bank_owners: Vec<Option<u64>>,
    /// Stable request IDs aligned with the next step's `state_slots` (from `set_active_seqs`).
    indexer_pending_seq_ids: Vec<u64>,
    /// Request IDs currently active in the scheduler (from `set_active_seqs`).
    indexer_pending_active_ids: Vec<u64>,
    /// Active slots whose bank was just populated by a prefix-snapshot restore and must be
    /// adopted when the sequence's bank is bound.
    indexer_fresh_slots: Vec<i32>,
    /// Host-RAM IndexPool prefix snapshots keyed by the engine's dedicated prefix slot indices;
    /// `None` when the IndexPool is inactive (<=2048) or prefix caching is disabled.
    indexer_prefix: Option<Hy41IndexerPrefixCache>,
    /// Hy4.1 vision tower scratch/state; `Some` iff the pack carries `vit.*` weights.
    vision: Option<vision::Hy41VisionState>,
    /// Persistent 3D MRoPE coordinate history (`[logical token] -> (t,h,w)`) for a VLM prompt
    /// whose IndexPool pooled-key MRoPE spans chunked prefill / decode steps.
    mrope_hist: Vec<[i32; 3]>,
    mrope_pool_active: bool,
    mrope_pool_tab_len: usize,
    mrope_max_positions: usize,
    mrope_pool_table: Option<onecat_ops::DeviceBuffer>,
    /// DFly2.1 speculative drafter state; `None` when `--mtp-steps 0`.
    pub(crate) dfly: Option<dfly::DflyState>,
    #[allow(dead_code)]
    max_batch: usize,
    graph_max_kv_len: i32,
    accel: AccelerationProfile,
}

impl Hy41FlashRank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp_size = plan.tp_size;
        let dims = Hy41Dims::from_config(model_cfg, tp_size)?;
        if plan.pp_size != 1 {
            bail!(
                "Hy4.1-flash M1 runner requires --pp 1 (pipeline parallel is not implemented; got pp_size={})",
                plan.pp_size
            );
        }
        if plan.mtp_steps > 8 {
            bail!(
                "Hy4.1-flash DFly2.1 supports --mtp-steps in 0..=7 (got {})",
                plan.mtp_steps
            );
        }
        if plan.enable_cudagraph {
            bail!(
                "Hy4.1-flash M1 runner is eager-only; pass --no-cudagraph (CUDA graph capture is M5)"
            );
        }
        if rank >= tp_size {
            bail!("Hy4.1-flash rank {rank} >= tp_size {tp_size}");
        }
        let stream = sess.compute_stream();
        let model_dir = model_cfg.sources.model_dir.clone();
        let (weights, engram_host) = weights::bind_weights(
            &arena,
            sess,
            &dims,
            rank,
            Some(model_dir.as_path()),
            stream,
        )?;
        let vision = if weights.vision.is_some() {
            Some(vision::Hy41VisionState::new(sess)?)
        } else {
            None
        };
        let dfly = if plan.mtp_steps > 0 {
            Some(dfly::init_dfly(
                sess,
                &arena,
                model_cfg,
                &dims,
                rank,
                plan.mtp_steps,
                stream,
            )?)
        } else {
            None
        };
        let dfly_reserve = if dfly.is_some() {
            dfly::scratch_bytes()
        } else {
            0
        };
        let bufs = Hy41Buffers::alloc(
            sess,
            plan,
            rank,
            dims.theta_dsa,
            dims.theta_swa,
            0,
            dfly_reserve,
            stream,
        )?;
        let indexer_enabled = bufs.indexer.is_some();
        let mrope_max_positions = plan.max_context.max(4096);
        let max_batch = crate::blocks::resolve_max_batch(plan);
        // Host-RAM prefix snapshots are only meaningful when the IndexPool state exists and the
        // engine's hybrid prefix cache can anchor them at block boundaries. Block-aligned
        // checkpoints must be 4-aligned for the pooled-key tail to be empty, so require
        // `block_size % 4 == 0` (the default 16); otherwise keep the old no-reuse behavior.
        let prefix_cache_enabled = indexer_enabled
            && plan.enable_prefix_cache
            && plan.block_size > 0
            && plan.block_size.is_multiple_of(types::HY41_INDEX_KPOOL);
        let active_state_slots = dfly::state_slot_count(max_batch, dfly.is_some());
        let indexer_prefix = prefix_cache_enabled.then(|| {
            let num_slots = configured_prefix_snapshot_slots();
            // Prefix snapshot slots must be disjoint from the scheduler's active state slots
            // (which include DFly MTP candidate headroom when the drafter is enabled).
            Hy41IndexerPrefixCache::new((active_state_slots + 1) as i32, num_slots)
        });
        let graph_max_kv_len = plan.max_context.min(262_144) as i32;
        if weights.dense_hq8 != 0 && weights.dense_fp16 != 0 {
            bail!(
                "Hy4.1 pack mixes dense HQ8 ({} projections) and F16 ({} projections); repack with one dense mode",
                weights.dense_hq8,
                weights.dense_fp16
            );
        }
        info!(
            dense_hq8 = weights.dense_hq8,
            dense_fp16 = weights.dense_fp16,
            "bound Hy4.1 dense projections"
        );
        info!(
            rank,
            tp = tp_size,
            hidden = dims.hidden,
            layers = dims.num_layers,
            local_dsa_heads = dims.local_dsa_heads,
            local_swa_heads = dims.local_swa_heads,
            kv_slots = bufs.kv_num_slots,
            usable_kv_blocks = bufs.usable_kv_blocks,
            l1_hot_blocks = bufs.l1_hot_blocks,
            l1_hot_plan_upper = plan.host_kv.l1_hot_virtual_blocks,
            l1_hot_reserve_gb = plan.scheduler.hy41_hot_reserve_gb,
            l1_hot_cfg_cap = plan.scheduler.hy41_hot_blocks,
            host_kv_mib = bufs
                .host_kv
                .as_ref()
                .map_or(0u64, |h| (h.host_slab_bytes() as u64) >> 20),
            host_kv_pages = bufs
                .host_kv
                .as_ref()
                .map_or(0usize, |h| h.total_virtual_blocks()),
            host_kv_page_bytes = bufs
                .host_kv
                .as_ref()
                .map_or(0usize, |h| h.host_page_bytes()),
            host_kv_fp8 = bufs.host_kv.as_ref().is_some_and(|h| h.is_fp8()),
            host_kv_hq8 = bufs.host_kv.as_ref().is_some_and(|h| h.is_hq8()),
            host_kv_replicas = plan.host_kv.kv_replica_group_size,
            kv_fp8 = bufs.kv_fp8,
            kv_hq8 = bufs.kv_hq8,
            block_size = bufs.block_size,
            t_cap = bufs.t_cap,
            max_batch,
            engram = engram_host.is_some(),
            vision = vision.is_some(),
            indexer_enabled,
            indexer_max_pools = bufs.indexer.as_ref().map_or(0, |ib| ib.max_pools),
            prefix_snapshots = indexer_prefix.as_ref().map_or(0, |c| c.num_slots()),
            prefix_snapshot_limit_bytes =
                prefix_snapshot_limit_bytes(plan.max_context),
            dfly = dfly.is_some(),
            dfly_steps = dfly.as_ref().map_or(0, |d| d.steps()),
            "initialized Hy41FlashRank (M1/M1.5 eager, DFly2.1 optional)"
        );
        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            dims,
            weights,
            engram_host,
            bufs,
            step_meta: StepMeta::default(),
            engram_hist: vec![[-1i32; 3]; max_batch.max(64)],
            indexer_banks: if indexer_enabled {
                vec![IndexerState::default(); max_batch]
            } else {
                Vec::new()
            },
            indexer_slot_banks: if indexer_enabled {
                vec![-1; active_state_slots]
            } else {
                Vec::new()
            },
            indexer_bank_owners: if indexer_enabled {
                vec![None; max_batch]
            } else {
                Vec::new()
            },
            indexer_pending_seq_ids: Vec::new(),
            indexer_pending_active_ids: Vec::new(),
            indexer_fresh_slots: Vec::new(),
            indexer_prefix,
            vision,
            mrope_hist: Vec::new(),
            mrope_pool_active: false,
            mrope_pool_tab_len: 0,
            mrope_max_positions,
            mrope_pool_table: None,
            dfly,
            max_batch,
            graph_max_kv_len,
            accel: plan.accel.clone(),
        })
    }

    /// Whether the M1.5 compressed IndexPool is active (`plan.max_context > 2048`).
    #[inline]
    pub(super) fn indexer_enabled(&self) -> bool {
        !self.indexer_banks.is_empty()
    }

    /// IndexPool bank currently bound to engine active-state slot `slot`.
    #[inline]
    pub(super) fn indexer_bank_for_slot(&self, slot: i32) -> Option<usize> {
        let idx = usize::try_from(slot).ok()?;
        let bank = *self.indexer_slot_banks.get(idx)?;
        (bank >= 0).then_some(bank as usize)
    }

    /// Called by the engine before each step's restore/forward with the step's stable request
    /// IDs (aligned with `state_slots`) and the full set of active running request IDs.
    pub(super) fn set_indexer_active_seqs(&mut self, seq_ids: &[u64], active_ids: &[u64]) {
        self.indexer_pending_seq_ids.clear();
        self.indexer_pending_seq_ids.extend_from_slice(seq_ids);
        self.indexer_pending_active_ids.clear();
        self.indexer_pending_active_ids.extend_from_slice(active_ids);
        if !active_ids.is_empty() {
            self.reconcile_indexer_banks(active_ids);
        }
    }

    /// Frees every bank whose owning request is no longer active, clearing all of its slot
    /// aliases (including held candidate slots) and resetting its host state.
    fn reconcile_indexer_banks(&mut self, active_ids: &[u64]) {
        for bank in 0..self.indexer_bank_owners.len() {
            let Some(owner) = self.indexer_bank_owners[bank] else {
                continue;
            };
            if active_ids.contains(&owner) {
                continue;
            }
            for slot in 0..self.indexer_slot_banks.len() {
                if self.indexer_slot_banks[slot] == bank as i32 {
                    self.indexer_slot_banks[slot] = -1;
                }
            }
            self.indexer_bank_owners[bank] = None;
            self.indexer_banks[bank] = IndexerState::default();
        }
        let keep: Vec<i32> = self
            .indexer_fresh_slots
            .iter()
            .copied()
            .filter(|&slot| self.indexer_bank_for_slot(slot).is_some())
            .collect();
        self.indexer_fresh_slots = keep;
    }

    /// Clears `slot`'s IndexPool bank mapping (does not reset the bank; ownership is managed by
    /// the request-ID lifecycle).
    pub(super) fn clear_indexer_slot(&mut self, slot: i32) {
        if let Some(idx) = usize::try_from(slot)
            .ok()
            .filter(|&i| i < self.indexer_slot_banks.len())
        {
            self.indexer_slot_banks[idx] = -1;
            self.indexer_fresh_slots.retain(|&s| s != slot);
        }
    }

    /// Binds `slot` to `bank` without changing ownership.
    pub(super) fn bind_indexer_slot(&mut self, slot: i32, bank: usize) -> Result<()> {
        if bank >= self.indexer_banks.len() {
            bail!("Hy4.1 IndexPool bank {bank} out of range (banks={})", self.indexer_banks.len());
        }
        let idx = usize::try_from(slot)
            .ok()
            .filter(|&i| i < self.indexer_slot_banks.len())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 IndexPool active slot {slot} outside usable slot range 0..{}",
                    self.indexer_slot_banks.len()
                )
            })?;
        self.indexer_slot_banks[idx] = bank as i32;
        Ok(())
    }

    /// Binds the bank owned by `seq_id` to its current engine state slot. Restored snapshots
    /// (marked fresh on the slot by `restore_gdn_states`) are adopted instead of re-allocated.
    pub(super) fn bind_indexer_seq(
        &mut self,
        seq_id: u64,
        slot: i32,
        live_slots: &[i32],
    ) -> Result<usize> {
        if !self.indexer_enabled() {
            bail!("Hy4.1 IndexPool bank requested while the IndexPool is disabled");
        }
        let idx = usize::try_from(slot)
            .ok()
            .filter(|&i| i < self.indexer_slot_banks.len())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 IndexPool active slot {slot} outside usable slot range 0..{}",
                    self.indexer_slot_banks.len()
                )
            })?;
        let mapped = self.indexer_slot_banks[idx];
        let fresh = self.indexer_fresh_slots.contains(&slot);
        if fresh && mapped >= 0 {
            let bank = mapped as usize;
            // A restored bank may have been allocated while another stale owner was present;
            // the restored sequence now owns it.
            if let Some(prev) = self.indexer_bank_owners[bank]
                && prev != seq_id
            {
                bail!(
                    "Hy4.1 IndexPool restored bank {bank} is already owned by request {prev} (new {seq_id})"
                );
            }
            self.indexer_bank_owners[bank] = Some(seq_id);
            self.bind_indexer_slot(slot, bank)?;
            self.indexer_fresh_slots.retain(|&s| s != slot);
            return Ok(bank);
        }
        // Existing bank of this request (slot rotated by DFly, or second step of the request).
        if let Some(bank) = self
            .indexer_bank_owners
            .iter()
            .position(|&owner| owner == Some(seq_id))
        {
            if let Ok(prev_bank) = usize::try_from(mapped)
                && prev_bank != bank
                && self.indexer_bank_owners.get(prev_bank) != Some(&Some(seq_id))
            {
                // Stale recycled-slot mapping: drop just this slot alias.
                self.indexer_slot_banks[idx] = -1;
            }
            self.bind_indexer_slot(slot, bank)?;
            self.indexer_fresh_slots.retain(|&s| s != slot);
            return Ok(bank);
        }
        // New request: take an unowned bank, else reclaim one whose owner is not active.
        let bank = self
            .indexer_bank_owners
            .iter()
            .enumerate()
            .find_map(|(b, owner)| {
                (owner.is_none() && !self.indexer_bank_reserved(b, live_slots)).then_some(b)
            })
            .or_else(|| {
                self.indexer_bank_owners.iter().enumerate().find_map(|(b, owner)| {
                    let owner = (*owner)?;
                    let active = self.indexer_pending_active_ids.is_empty()
                        || self.indexer_pending_active_ids.contains(&owner);
                    let live_mapped = live_slots
                        .iter()
                        .any(|&ls| self.indexer_bank_for_slot(ls) == Some(b));
                    (!active && !live_mapped).then_some(b)
                })
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 IndexPool has no free sequence bank for request {seq_id} slot {slot} \
                     (banks={}, owners={:?}, active={:?}, slot_banks={:?}, fresh={:?})",
                    self.indexer_banks.len(),
                    self.indexer_bank_owners,
                    self.indexer_pending_active_ids,
                    self.indexer_slot_banks,
                    self.indexer_fresh_slots
                )
            })?;
        for i in 0..self.indexer_slot_banks.len() {
            if self.indexer_slot_banks[i] == bank as i32 {
                self.indexer_slot_banks[i] = -1;
            }
        }
        self.indexer_bank_owners[bank] = Some(seq_id);
        self.indexer_banks[bank] = IndexerState::default();
        self.indexer_slot_banks[idx] = bank as i32;
        self.indexer_fresh_slots.retain(|&s| s != slot);
        Ok(bank)
    }

    /// Whether `bank` is currently mapped to a live slot or a freshly restored slot that is
    /// waiting to be adopted by its sequence. Used to keep simultaneous prefix-cache restores
    /// from allocating the same bank twice.
    fn indexer_bank_reserved(&self, bank: usize, live_slots: &[i32]) -> bool {
        live_slots
            .iter()
            .any(|&ls| self.indexer_bank_for_slot(ls) == Some(bank))
            || self
                .indexer_fresh_slots
                .iter()
                .any(|&s| self.indexer_bank_for_slot(s) == Some(bank))
    }

    /// Unkeyed fallback for legacy/manual step inputs without request IDs.
    pub(super) fn ensure_indexer_bank_for_slot(
        &mut self,
        slot: i32,
        live_slots: &[i32],
    ) -> Result<usize> {
        if !self.indexer_enabled() {
            bail!("Hy4.1 IndexPool bank requested while the IndexPool is disabled");
        }
        let idx = usize::try_from(slot)
            .ok()
            .filter(|&i| i < self.indexer_slot_banks.len())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 IndexPool active slot {slot} outside usable slot range 0..{}",
                    self.indexer_slot_banks.len()
                )
            })?;
        if self.indexer_slot_banks[idx] >= 0 {
            return Ok(self.indexer_slot_banks[idx] as usize);
        }
        let bank = self
            .indexer_bank_owners
            .iter()
            .enumerate()
            .find_map(|(b, owner)| {
                (owner.is_none() && !self.indexer_bank_reserved(b, live_slots)).then_some(b)
            })
            .or_else(|| {
                self.indexer_bank_owners.iter().enumerate().find_map(|(b, owner)| {
                    let owner = (*owner)?;
                    let active = self.indexer_pending_active_ids.is_empty()
                        || self.indexer_pending_active_ids.contains(&owner);
                    let live_mapped = live_slots
                        .iter()
                        .any(|&ls| self.indexer_bank_for_slot(ls) == Some(b));
                    (!active && !live_mapped).then_some(b)
                })
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 IndexPool has no free sequence bank for active slot {slot} \
                     (banks={}, owners={:?}, slot_banks={:?}, fresh={:?})",
                    self.indexer_banks.len(),
                    self.indexer_bank_owners,
                    self.indexer_slot_banks,
                    self.indexer_fresh_slots
                )
            })?;
        for i in 0..self.indexer_slot_banks.len() {
            if self.indexer_slot_banks[i] == bank as i32 {
                self.indexer_slot_banks[i] = -1;
            }
        }
        self.indexer_bank_owners[bank] = None;
        self.indexer_banks[bank] = IndexerState::default();
        self.indexer_slot_banks[idx] = bank as i32;
        Ok(bank)
    }

    /// Allocates a bank for a prefix-cache restore (ownership is assigned when the restored
    /// sequence is prepared for its first step).
    pub(super) fn allocate_indexer_bank_for_restore(
        &mut self,
        slot: i32,
        live_slots: &[i32],
    ) -> Result<usize> {
        self.clear_indexer_slot(slot);
        self.ensure_indexer_bank_for_slot(slot, live_slots)
    }

    /// Marks `slot` as freshly populated by a prefix-cache restore.
    pub(super) fn mark_indexer_slot_fresh(&mut self, slot: i32) {
        if slot >= 0 && !self.indexer_fresh_slots.contains(&slot) {
            self.indexer_fresh_slots.push(slot);
        }
    }

    /// Consumes the freshly-restored mark for `slot`.
    pub(super) fn take_indexer_slot_fresh(&mut self, slot: i32) -> bool {
        let fresh = self.indexer_fresh_slots.contains(&slot);
        self.indexer_fresh_slots.retain(|&s| s != slot);
        fresh
    }

    /// Releases active-state slot aliases back to the bank pool. Bank ownership/state is
    /// reclaimed by request-ID reconciliation on the next `set_active_seqs`.
    pub(super) fn release_indexer_slots(&mut self, slots: &[i32]) {
        for &slot in slots {
            self.clear_indexer_slot(slot);
        }
    }

}
