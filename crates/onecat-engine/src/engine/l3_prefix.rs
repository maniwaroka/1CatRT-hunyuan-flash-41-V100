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
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_kv::{
    L3LoadPlan, L3RankSum, L3SavePlan, L3StoreConfig, Xxh64, l3_entry_dir, l3_kv_rank_path,
    l3_state_rank_path, l3_sum_rank_path, l3_tmp_dir, write_rank_sum,
};
use onecat_ops::{Event, HostMutPtr, HostPtr, OnecatStream, PinnedBuf};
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
             cache (e.g. --l3-nvme-dir /var/cache/hy41/l3)",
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
/// Batched KV write buffer for L3 saves (8 MiB): one streaming xxh64 over the concatenated
/// layer slices + ~600 sequential writes for a 100K shared entry instead of per-block writes.
const L3_WRITE_CHUNK_BYTES: usize = 8 << 20;

fn flush_l3_kv_write(
    kh: &mut Xxh64,
    kvf: &mut File,
    buf: &mut Vec<u8>,
    kv_len: &mut u64,
) -> Result<()> {
    if !buf.is_empty() {
        kh.update(buf);
        kvf.write_all(buf)?;
        *kv_len += buf.len() as u64;
        buf.clear();
    }
    Ok(())
}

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

/// Executes planned L3 restores on one rank: reads this rank's `kv.r{rank}.bin` slices and
/// `state.r{rank}.bin`, H2D-copies KV blocks into their L1 physical blocks and installs the
/// state blob into the dedicated prefix slot. Runs before `restore_gdn_states`/forward.
pub(super) fn execute_l3_loads(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    plans: &[L3LoadPlan],
    stream: OnecatStream,
) -> Result<()> {
    if plans.is_empty() {
        return Ok(());
    }
    let root = ctx.plan.scheduler.topology.l3_nvme_dir.as_path();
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
        let dir = l3_entry_dir(&root, plan.hash);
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
        // Shared files stay in the page cache so sibling ranks read them from RAM (4.9 GB total
        // for a 100K entry instead of 19.6 GB); per-rank files are dropped after use.
        if !plan.kv_shared {
            fadvise_dontneed(&kv_file, 0, 0);
        }
        if plan.state_bytes > 0 {
            let sp = l3_state_rank_path(&dir, state_rank);
            let mut sf = File::open(&sp).with_context(|| format!("open {}", sp.display()))?;
            let mut sbuf = vec![0u8; plan.state_bytes];
            sf.read_exact(&mut sbuf)
                .with_context(|| format!("read {}", sp.display()))?;
            st.runner.l3_import_state_blob(plan.state_slot, &sbuf)?;
            if !plan.state_shared {
                fadvise_dontneed(&sf, 0, 0);
            }
        }
    }
    Ok(())
}

/// Executes planned L3 checkpoint saves on one rank. Failures are logged and leave only a partial
/// staging dir without `sum.r{rank}`; the coordinator's commit then drops the entry cleanly
/// without failing the user step.
pub(super) fn execute_l3_saves(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    plans: &[L3SavePlan],
    stream: OnecatStream,
) {
    if plans.is_empty() {
        return;
    }
    let root = ctx.plan.scheduler.topology.l3_nvme_dir.as_path();
    for plan in plans {
        if plan.kv_shared != plan.state_shared {
            warn!(
                rank = ctx.rank,
                hash = format!("{:016x}", plan.hash),
                "L3 save: unsupported mixed shared flags; entry skipped"
            );
            continue;
        }
        // Shared replica entry: only rank 0 exports and writes `kv.r0.bin`/`state.r0.bin`/`sum.r0`;
        // other ranks return immediately (the step's all-rank ack still gates the coordinator
        // commit, and rank 0's data is byte-identical to theirs).
        let shared = plan.kv_shared;
        if shared && ctx.rank != 0 {
            continue;
        }
        if let Err(e) = save_one_rank(ctx, st, plan, &root, stream) {
            warn!(
                rank = ctx.rank,
                hash = format!("{:016x}", plan.hash),
                tokens = plan.token_count,
                error = %e,
                "L3 prefix save failed; entry skipped"
            );
            let dir = l3_tmp_dir(&root, plan.hash);
            let _ = fs::remove_file(l3_sum_rank_path(&dir, if shared { 0 } else { ctx.rank }));
        }
    }
}

fn save_one_rank(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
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
    let dir = l3_tmp_dir(root, plan.hash);
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let kv_path = l3_kv_rank_path(&dir, owned);
    let mut kvf = File::create(&kv_path).with_context(|| format!("create {}", kv_path.display()))?;
    let host_pages = use_host_kv_pages(st, block_bytes);
    let mut stage = if host_pages {
        Some(KvPageStage::new(ctx, block_bytes)?)
    } else {
        None
    };
    let mut kh = Xxh64::new(0);
    let mut kv_len = 0u64;
    let mut wbuf: Vec<u8> = Vec::with_capacity(L3_WRITE_CHUNK_BYTES + block_bytes);
    for &phys in &plan.blocks {
        if let Some(ref mut stage) = stage {
            let dst = HostMutPtr::from_mut_slice(stage.page.as_mut_slice());
            let copied = st.runner.evict_kv_block_to_host_async(
                phys as usize,
                dst,
                stream,
                &stage.done,
            )?;
            if copied != block_bytes {
                bail!(
                    "Host-KV L3 export block {phys} copied {copied} bytes, expected {block_bytes}"
                );
            }
            stage
                .done
                .sync()
                .with_context(|| format!("sync L3 export block {phys}"))?;
            wbuf.extend_from_slice(stage.page.as_slice());
        } else {
            let bytes = st.runner.l3_export_kv_block(phys, stream)?;
            if bytes.len() != block_bytes {
                bail!(
                    "exported block {phys} has {} bytes, expected {block_bytes}",
                    bytes.len()
                );
            }
            wbuf.extend_from_slice(&bytes);
        }
        if wbuf.len() >= L3_WRITE_CHUNK_BYTES {
            flush_l3_kv_write(&mut kh, &mut kvf, &mut wbuf, &mut kv_len)?;
        }
    }
    flush_l3_kv_write(&mut kh, &mut kvf, &mut wbuf, &mut kv_len)?;
    if kv_len != plan.n_blocks as u64 * block_bytes as u64 {
        bail!(
            "L3 save hash {:016x}: exported {kv_len} bytes, expected {} (blocks={}, block_bytes={block_bytes})",
            plan.hash,
            plan.n_blocks as u64 * block_bytes as u64,
            plan.n_blocks
        );
    }
    info!(
        rank,
        hash = format!("{:016x}", plan.hash),
        blocks = plan.n_blocks,
        bytes = kv_len,
        "L3 prefix KV export complete"
    );
    kvf.sync_data().ok();
    fadvise_dontneed(&kvf, 0, 0);
    let mut sh = Xxh64::new(0);
    let mut state_len = 0u64;
    if let Some(blob) = st.runner.l3_export_state_blob(plan.state_slot)? {
        let sp = l3_state_rank_path(&dir, owned);
        let mut sf = File::create(&sp).with_context(|| format!("create {}", sp.display()))?;
        sf.write_all(&blob)?;
        sh.update(&blob);
        state_len = blob.len() as u64;
        sf.sync_data().ok();
        fadvise_dontneed(&sf, 0, 0);
    }
    let sum = L3RankSum {
        kv_len,
        kv_hash: kh.finish(),
        state_len,
        state_hash: sh.finish(),
    };
    write_rank_sum(&dir, owned, &sum)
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
        "persistent SSD L3 prefix cache enabled"
    );
}
