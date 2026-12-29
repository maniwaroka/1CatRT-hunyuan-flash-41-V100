// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Persistent SSD L3 prefix cache: plan config, fingerprint and worker data path.
//
// The scheduler/admission side lives in `scheduler/prefix.rs` + `scheduler/batch.rs`; this module
// carries the shared `L3PlanConfig`, computes the model/pack fingerprint, and executes the
// rank-worker disk <-> GPU copies for L3 restore (`L3LoadPlan`) and checkpoint save (`L3SavePlan`).
// All reads drop their page-cache pages via `fadvise(DONTNEED)` so multi-GB L3 traffic does not
// evict the host-warmed Engram/PLE table from RAM.

use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_kv::l3_format::{
    L3ChainBoundary, L3_CHAIN_MANIFEST_FILE, L3_CHAIN_STATES_FILE, encode_chain_manifest,
};
use onecat_kv::{
    L3LoadPlan, L3RankSum, L3SavePlan, L3StoreConfig, Xxh64, l3_entry_dir, l3_kv_rank_path,
    l3_state_rank_path, l3_tmp_dir, write_rank_sum,
};
use onecat_ops::{Event, HostPtr, OnecatStream, PinnedBuf};
use onecat_ops::host::fadvise_dontneed;
use onecat_plan::{EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan};
use tracing::{info, warn};

use super::rank_worker_init::{ActiveRankState, RankCtx};
use super::types::RankInitReport;

/// Scheduler-visible L3 configuration (bound to one `L3StoreConfig` plus the state-size scaling
/// used to reserve space before workers report the exact state blob length).
#[derive(Debug, Clone)]
pub(crate) struct L3PlanConfig {
    pub store: L3StoreConfig,
    pub max_context: usize,
    pub state_max_bytes: usize,
}

impl L3PlanConfig {
    /// Conservative upper bound on one rank's state blob for a `token_count` prefix.
    #[inline]
    pub(crate) fn state_bytes_est(&self, token_count: usize) -> usize {
        let scaled = (self.state_max_bytes as u128 * token_count as u128)
            / (self.max_context.max(1) as u128);
        (scaled as usize).min(self.state_max_bytes.saturating_add(32 * 1024))
    }

    #[inline]
    pub(crate) fn root(&self) -> &Path {
        &self.store.root
    }
}

/// Resolves the L3 plan config from CLI/topology + runner-reported geometry. Returns `Ok(None)`
/// when L3 is disabled (gb == 0), or when the loaded runner does not expose the L3 hooks.
pub(super) fn build_l3_plan_config(
    plan: &SM70ExecutionPlan,
    model_cfg: &ModelConfig,
    config: &EngineConfig,
    reports: &[RankInitReport],
) -> Result<Option<L3PlanConfig>> {
    let topo = plan.scheduler.topology;
    if !(topo.l3_nvme_gb.is_finite() && topo.l3_nvme_gb > 0.0) {
        if !topo.l3_nvme_dir.is_empty() {
            warn!(
                dir = topo.l3_nvme_dir.as_str(),
                "--l3-nvme-dir is set but --l3-nvme-gb is 0; persistent SSD L3 prefix cache disabled"
            );
        }
        return Ok(None);
    }
    if topo.l3_nvme_dir.is_empty() {
        bail!(
            "--l3-nvme-gb {} requires --l3-nvme-dir <cache_dir> for the persistent SSD L3 prefix \
             cache (e.g. --l3-nvme-dir <cache-root>/hy41-l3-cache)",
            topo.l3_nvme_gb
        );
    }
    if topo.dp_size > 1 || plan.scheduler.pd_role != PdRole::Colocated || !plan.enable_prefix_cache
    {
        warn!(
            dp_size = topo.dp_size,
            pd_role = ?plan.scheduler.pd_role,
            prefix_cache = plan.enable_prefix_cache,
            "persistent SSD L3 prefix cache only runs on the single-node colocated engine with \
             prefix caching enabled; L3 disabled"
        );
        return Ok(None);
    }
    let n_ranks = plan.tp_size.max(1);
    let kv_block_bytes = reports.iter().map(|r| r.l3_kv_block_bytes).min().unwrap_or(0);
    let state_max_bytes = reports.iter().map(|r| r.l3_state_max_bytes).min().unwrap_or(0);
    let supported = reports.len() == n_ranks
        && kv_block_bytes > 0
        && state_max_bytes > 0
        && reports
            .iter()
            .all(|r| r.l3_kv_block_bytes == kv_block_bytes && r.l3_state_max_bytes == state_max_bytes);
    if !supported {
        warn!(
            kv_block_bytes,
            state_max_bytes,
            ranks = reports.len(),
            "loaded runner does not expose Hy4.1 L3 KV-block/state hooks; persistent SSD L3 prefix \
             cache disabled"
        );
        return Ok(None);
    }
    let max_bytes = (f64::from(topo.l3_nvme_gb) * 1024.0 * 1024.0 * 1024.0) as u64;
    if max_bytes < kv_block_bytes as u64 * n_ranks as u64 {
        bail!(
            "--l3-nvme-gb {} is smaller than one KV block across {} ranks",
            topo.l3_nvme_gb,
            n_ranks
        );
    }
    // LP3 replica dedup: Hy4.1 TP ranks hold byte-identical KV blocks + IndexPool snapshots,
    // so a shared entry stores one KV + one state file (rank 0) instead of n_ranks copies.
    // Only when every rank reports the capability and DCP is off (no KV sharding across ranks).
    let shared = n_ranks > 1
        && plan.dcp_size == 1
        && reports.iter().all(|r| r.l3_shared_tp_replicas);
    let model_fp = l3_model_fingerprint(model_cfg, plan, config, kv_block_bytes);
    let store = L3StoreConfig {
        root: topo.l3_nvme_dir.as_path(),
        max_bytes,
        block_size: plan.block_size,
        kv_block_bytes,
        n_ranks,
        model_fp,
        kv_shared: shared,
        state_shared: shared,
    };
    Ok(Some(L3PlanConfig {
        store,
        max_context: plan.max_context,
        state_max_bytes,
    }))
}

/// Deterministic fingerprint of the model/pack/KV geometry; entries written under another
/// fingerprint are rejected and cleaned on open.
fn l3_model_fingerprint(
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    config: &EngineConfig,
    kv_block_bytes: usize,
) -> u64 {
    let pack_dir = if config.pack_dir.as_os_str().is_empty() {
        model_cfg.sources.pack_dir.clone()
    } else {
        config.pack_dir.clone()
    };
    let key = format!(
        "hy41l3|{}|{}|{:?}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        model_cfg.architecture,
        model_cfg.model_type,
        model_cfg.quant_scheme,
        model_cfg.hidden_size,
        model_cfg.num_hidden_layers,
        model_cfg.vocab_size,
        model_cfg.num_attention_heads,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
        plan.block_size,
        kv_block_bytes,
        plan.kv_codec.as_str(),
        config.model_path.display(),
    ) + "|" + &pack_dir.display().to_string();
    onecat_kv::xxh64(key.as_bytes(), 0x4C33_5052_4546_4958)
}

/// Reusable pinned 756 KiB staging page + completion event for the overflow-aware Host-KV
/// prefix-page hooks. One page holds `[layer][block_size][576]` FP16 = 774,144 B, the same
/// layout as `kv.r{rank}.bin`; `PinnedBuf` is allocated once per L3 load/save call and reused
/// for every block (event sync before reuse so async DMA never races the next block).
struct KvPageStage {
    page: PinnedBuf<u8>,
    done: Event,
}

impl KvPageStage {
    fn new(ctx: &RankCtx, bytes: usize) -> Result<Self> {
        let page = PinnedBuf::<u8>::zeroed(bytes)
            .with_context(|| format!("allocate pinned L3 staging page ({bytes} B)"))?;
        let done = Event::new(&ctx.sess, false).context("create L3 staging event")?;
        Ok(Self { page, done })
    }
}

/// Uses the Host-KV `evict_kv_block_to_host_async` / `prefetch_kv_block_from_host_async` hooks
/// whenever the runner exposes a Host-KV page matching the L3 block size. Hy4.1 reports
/// `kv_host_bytes_per_block == 774,144 == l3_kv_block_bytes`; these hooks are overflow-aware
/// (Fast Path: 42 layer-slice DMA copies to/from the GPU identity hot block; overflow mode:
/// authoritative pinned Host pages + hot-tag clear), so L3 virtual blocks > `l1_hot_blocks`
/// restore/save correctly instead of indexing the small GPU hot `kv_cache` by virtual id.
#[inline]
fn use_host_kv_pages(st: &ActiveRankState, block_bytes: usize) -> bool {
    let host_bytes = st.runner.kv_host_bytes_per_block();
    host_bytes > 0 && host_bytes == block_bytes
}

/// Executes planned L3 restores on one rank: reads this rank's KV slices (from the endpoint
/// entry named by `entry_hash`; a chain-boundary hit reads only the first `n_blocks`) and the
/// endpoint or chain state blob, H2D-copies KV blocks into their L1 physical blocks and installs
/// the state blob into the dedicated prefix slot.
pub(super) fn execute_l3_loads(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    plans: &[L3LoadPlan],
    stream: OnecatStream,
) -> Result<()> {
    if plans.is_empty() {
        return Ok(());
    }
    let rank = ctx.rank;
    let block_bytes = st.runner.l3_kv_block_bytes();
    if block_bytes == 0 {
        bail!("L3 load: runner reports 0 L3 KV block bytes");
    }
    let host_pages = use_host_kv_pages(st, block_bytes);
    let mut stage = if host_pages {
        Some(KvPageStage::new(ctx, block_bytes)?)
    } else {
        None
    };
    let mut buf = if host_pages { Vec::new() } else { vec![0u8; block_bytes] };
    for plan in plans {
        let dir = l3_entry_dir(&plan.root, plan.entry_hash);
        // Shared entries store one KV/state copy (rank 0); all ranks read the same files so the
        // OS page cache dedups disk traffic. Legacy v1 entries keep per-rank files.
        let kv_rank = if plan.kv_shared { 0 } else { rank };
        let state_rank = if plan.state_shared { 0 } else { rank };
        let kv_path = l3_kv_rank_path(&dir, kv_rank);
        let kv_file =
            File::open(&kv_path).with_context(|| format!("open {}", kv_path.display()))?;
        let kv_len = plan.n_blocks as u64 * block_bytes as u64;
        for &(logical, phys) in &plan.blocks {
            let off = logical as u64 * block_bytes as u64;
            if off + block_bytes as u64 > kv_len {
                bail!(
                    "L3 load hash {:016x}: logical block {logical} outside {} blocks",
                    plan.hash,
                    plan.n_blocks
                );
            }
            if let Some(ref mut stage) = stage {
                kv_file
                    .read_exact_at(stage.page.as_mut_slice(), off)
                    .with_context(|| format!("read {}", kv_path.display()))?;
                let src = HostPtr::from_slice(stage.page.as_slice());
                let copied = st.runner.prefetch_kv_block_from_host_async(
                    src,
                    phys as usize,
                    stream,
                    &stage.done,
                )?;
                if copied != block_bytes {
                    bail!(
                        "Host-KV L3 prefetch block {phys} copied {copied} bytes, expected {block_bytes}"
                    );
                }
                stage
                    .done
                    .sync()
                    .with_context(|| format!("sync L3 prefetch block {phys}"))?;
            } else {
                kv_file
                    .read_exact_at(&mut buf, off)
                    .with_context(|| format!("read {}", kv_path.display()))?;
                st.runner.l3_import_kv_block(phys, &buf, stream)?;
            }
        }
        if !plan.kv_shared {
            fadvise_dontneed(&kv_file, 0, 0);
        }
        if plan.state_bytes > 0 {
            let (sp, off, shared_file) = if !plan.state_path.as_os_str().is_empty() {
                // Chain state slice bundled in the parent entry's chain_states.bin.
                (plan.state_path.clone(), plan.state_offset, true)
            } else {
                (l3_state_rank_path(&dir, state_rank), 0, plan.state_shared)
            };
            let sf = File::open(&sp).with_context(|| format!("open {}", sp.display()))?;
            let mut sbuf = vec![0u8; plan.state_bytes];
            sf.read_exact_at(&mut sbuf, off)
                .with_context(|| format!("read {}", sp.display()))?;
            st.runner.l3_import_state_blob(plan.state_slot, &sbuf)?;
            if !shared_file {
                fadvise_dontneed(&sf, 0, 0);
            }
        }
    }
    Ok(())
}

/// Gathers the KV prefix bytes for one save plan. Host-KV pages are authoritative and updated on
/// every scatter, so this is a pinned-memory memcpy (no GPU sync/export). Falls back to the GPU
/// export hook only if a block is not host-resident.
fn gather_kv_bytes(
    st: &ActiveRankState,
    plan: &L3SavePlan,
    block_bytes: usize,
    stream: OnecatStream,
) -> Result<Vec<u8>> {
    let mut kv = Vec::with_capacity(plan.n_blocks * block_bytes);
    for &phys in &plan.blocks {
        let before = kv.len();
        // The host visit callback yields one slice per layer (42 slices per block); append all
        // of them and validate the total block length.
        let ok = st.runner.l3_visit_host_resident_kv_block(phys, &mut |slice| {
            kv.extend_from_slice(slice);
            Ok(())
        })?;
        if ok {
            if kv.len() - before != block_bytes {
                bail!(
                    "host KV block {phys} yielded {} bytes, expected {block_bytes}",
                    kv.len() - before
                );
            }
        } else {
            kv.truncate(before);
            let bytes = st.runner.l3_export_kv_block(phys, stream)?;
            if bytes.len() != block_bytes {
                bail!(
                    "exported block {phys} has {} bytes, expected {block_bytes}",
                    bytes.len()
                );
            }
            kv.extend_from_slice(&bytes);
        }
    }
    Ok(kv)
}

/// Writes one entry's files and the final atomic `sum.r{owned}` marker in a background thread.
#[allow(clippy::too_many_arguments)]
fn write_entry_files(
    root: &Path,
    hash: u64,
    owned: usize,
    kv: &[u8],
    state: &[u8],
    chain_states: &[u8],
    chain_manifest: &[u8],
    sum: &L3RankSum,
) -> Result<()> {
    let dir = l3_tmp_dir(root, hash);
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let write_synced = |path: &Path, bytes: &[u8]| -> Result<()> {
        let mut f = File::create(path).with_context(|| format!("create {}", path.display()))?;
        f.write_all(bytes)?;
        f.sync_data().ok();
        Ok(())
    };
    write_synced(&l3_kv_rank_path(&dir, owned), kv)?;
    if !state.is_empty() {
        write_synced(&l3_state_rank_path(&dir, owned), state)?;
    }
    if owned == 0 && !chain_manifest.is_empty() {
        write_synced(&dir.join(L3_CHAIN_STATES_FILE), chain_states)?;
        write_synced(&dir.join(L3_CHAIN_MANIFEST_FILE), chain_manifest)?;
    }
    // `sum.r{owned}` is written atomically last and is the coordinator's completion marker.
    write_rank_sum(&dir, owned, sum)?;
    Ok(())
}

/// Plans and queues one asynchronous L3 checkpoint save. The worker copies authoritative host
/// KV pages + state snapshots into owned buffers (fast pinned memcpy, no SSD I/O on the TTFT
/// path), then a background thread writes the entry directly to the SSD; the scheduler commits
/// the entry once `sum.r0` appears.
fn queue_async_save(
    ctx: &RankCtx,
    st: &ActiveRankState,
    plan: &L3SavePlan,
    root: &Path,
    stream: OnecatStream,
) -> Result<()> {
    let rank = ctx.rank;
    let block_bytes = st.runner.l3_kv_block_bytes();
    if block_bytes == 0 {
        bail!("runner reports 0 L3 KV block bytes");
    }
    if plan.blocks.len() != plan.n_blocks {
        bail!(
            "save plan has {} blocks for n_blocks {}",
            plan.blocks.len(),
            plan.n_blocks
        );
    }
    let owned = if plan.kv_shared { 0 } else { rank };
    let kv = gather_kv_bytes(st, plan, block_bytes, stream)?;
    let kv_len = kv.len() as u64;
    let state = st
        .runner
        .l3_export_state_blob(plan.state_slot)?
        .unwrap_or_default();
    let state_hash = if state.is_empty() {
        0
    } else {
        onecat_kv::xxh64(&state, 0)
    };
    // Build state-only chain records (periodic/fork checkpoints) in token order. KV prefix
    // checksums are computed in one streaming pass over the already-gathered KV buffer.
    let bs = ctx.plan.block_size.max(1);
    let mut chain_pairs: Vec<(u64, usize, Vec<u8>)> = Vec::new();
    for cs in &plan.chain_states {
        if cs.token_count == 0
            || cs.token_count >= plan.token_count
            || !cs.token_count.is_multiple_of(bs)
        {
            continue;
        }
        if let Some(blob) = st.runner.l3_export_state_blob(cs.state_slot)?
            && !blob.is_empty()
        {
            chain_pairs.push((cs.hash, cs.token_count, blob));
        }
    }
    chain_pairs.sort_by_key(|(_, t, _)| *t);
    let mut chain_states_buf: Vec<u8> = Vec::new();
    let mut records: Vec<L3ChainBoundary> = Vec::new();
    let mut kh = Xxh64::new(0);
    let mut hashed = 0usize;
    for (ch, tokens, blob) in &chain_pairs {
        let end = (*tokens / bs) * block_bytes;
        if end > kv.len() || end < hashed {
            continue;
        }
        kh.update(&kv[hashed..end]);
        hashed = end;
        let prefix_hash = kh.finish();
        let state_offset = chain_states_buf.len() as u64;
        chain_states_buf.extend_from_slice(blob);
        records.push(L3ChainBoundary {
            hash: *ch,
            token_count: *tokens as u64,
            n_blocks: (*tokens / bs) as u64,
            state_offset,
            state_len: blob.len() as u64,
            state_hash: onecat_kv::xxh64(blob, 0),
            kv_prefix_hash: prefix_hash,
        });
    }
    kh.update(&kv[hashed..]);
    let kv_hash = kh.finish();
    let chain_manifest = if records.is_empty() {
        Vec::new()
    } else {
        encode_chain_manifest(&records)
    };
    let sum = L3RankSum {
        kv_len,
        kv_hash,
        state_len: state.len() as u64,
        state_hash,
    };
    info!(
        rank,
        hash = format!("{:016x}", plan.hash),
        blocks = plan.n_blocks,
        bytes = kv_len,
        chain = records.len(),
        "L3 prefix checkpoint queued for async SSD write"
    );
    let root_buf = root.to_path_buf();
    let hash = plan.hash;
    let owned_rank = owned;
    let spawned = std::thread::Builder::new()
        .name(format!("l3-write-{hash:016x}"))
        .spawn(move || {
            if let Err(e) = write_entry_files(
                &root_buf,
                hash,
                owned_rank,
                &kv,
                &state,
                &chain_states_buf,
                &chain_manifest,
                &sum,
            ) {
                warn!(
                    hash = format!("{hash:016x}"),
                    error = %e,
                    "L3 async SSD write failed; entry dropped"
                );
                let _ = fs::remove_dir_all(l3_tmp_dir(&root_buf, hash));
            }
        });
    if let Err(e) = spawned {
        let _ = fs::remove_dir_all(l3_tmp_dir(root, plan.hash));
        bail!("failed to spawn L3 async writer: {e}");
    }
    Ok(())
}

/// Executes planned L3 checkpoint saves on one rank. Data is gathered synchronously from
/// authoritative host pages/state snapshots and written to the SSD in a background thread; the
/// coordinator commits the entry once the final sum file appears.
pub(super) fn execute_l3_saves(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    plans: &[L3SavePlan],
    stream: OnecatStream,
) {
    if plans.is_empty() {
        return;
    }
    let root_buf = ctx.plan.scheduler.topology.l3_nvme_dir.as_path();
    let root = root_buf.as_path();
    for plan in plans {
        if plan.kv_shared != plan.state_shared {
            warn!(
                rank = ctx.rank,
                hash = format!("{:016x}", plan.hash),
                "L3 save: unsupported mixed shared flags; entry skipped"
            );
            continue;
        }
        let shared = plan.kv_shared;
        if shared && ctx.rank != 0 {
            continue;
        }
        if let Err(e) = queue_async_save(ctx, st, plan, root, stream) {
            warn!(
                rank = ctx.rank,
                hash = format!("{:016x}", plan.hash),
                tokens = plan.token_count,
                error = %e,
                "L3 prefix save failed; entry skipped"
            );
            let dir = l3_tmp_dir(root, plan.hash);
            let _ = fs::remove_dir_all(&dir);
        }
    }
}

/// Startup summary log line for the persistent L3 tier.
pub(super) fn log_l3_config(cfg: &L3PlanConfig) {
    info!(
        dir = %cfg.root().display(),
        max_gib = cfg.store.max_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        block_size = cfg.store.block_size,
        kv_block_bytes = cfg.store.kv_block_bytes,
        n_ranks = cfg.store.n_ranks,
        kv_shared = cfg.store.kv_shared,
        state_shared = cfg.store.state_shared,
        stored_copies = if cfg.store.kv_shared { 1 } else { cfg.store.n_ranks },
        state_max_mb = cfg.state_max_bytes as f64 / (1024.0 * 1024.0),
        "persistent SSD L3 prefix cache enabled (single-KV chain states)"
    );
}
