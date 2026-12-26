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
    /// Persistent M1.5 IndexPool state; `None` when `max_context <= 2048` (M1 path unchanged).
    indexer_state: Option<IndexerState>,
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
        let indexer_enabled = plan.max_context > types::HY41_DSA_CAUSAL_LIMIT;
        if indexer_enabled && plan.max_concurrency > 1 {
            bail!(
                "Hy4.1-flash M1.5 IndexPool keeps a single active IndexPool state and requires \
                 --max-concurrency 1 (got {})",
                plan.max_concurrency
            );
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
            indexer_state: indexer_enabled.then(IndexerState::default),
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
        self.indexer_state.is_some()
    }
}
