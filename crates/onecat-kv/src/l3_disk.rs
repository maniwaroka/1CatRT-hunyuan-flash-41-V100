// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Persistent SSD-backed L3 prefix cache manager (capacity/LRU/checksums/recovery).
//
// The on-disk formats and path helpers live in `l3_format.rs`. This module owns the runtime
// bookkeeping: index of committed entries, LRU ticks (`index.bin`), bounded capacity with LRU
// eviction, staged writes (`.tmp-<hash>` -> coordinator commit/rename), streaming validation of
// every payload byte before an admission hit, and restart recovery from `entries/*/meta`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::l3_format::*;

/// Configuration of one [`L3DiskCache`] instance.
#[derive(Debug, Clone)]
pub struct L3StoreConfig {
    pub root: PathBuf,
    pub max_bytes: u64,
    pub block_size: usize,
    pub kv_block_bytes: usize,
    pub n_ranks: usize,
    pub model_fp: u64,
    /// v2 dedup: TP ranks hold identical KV blocks -> store one `kv.r0.bin` (leader rank 0).
    /// Must equal `state_shared` (both shared or both per-rank); legacy v1 entries stay readable.
    pub kv_shared: bool,
    /// v2 dedup: TP ranks hold identical IndexPool state -> store one `state.r0.bin`.
    pub state_shared: bool,
}

/// Request to reserve space for one entry before workers write it.
#[derive(Debug, Clone)]
pub struct L3WriteRequest {
    pub hash: u64,
    pub token_count: usize,
    pub n_blocks: usize,
    /// Upper-bound per-rank state blob bytes used for LRU reservation; the actual length read
    /// from `sum.r*` at commit replaces it in the accounting.
    pub state_bytes_est: usize,
    /// When true the entry must carry a non-empty hybrid state blob on every rank.
    pub require_state: bool,
}

/// Reservation returned by [`L3DiskCache::begin_write`]; call [`L3DiskCache::commit_write`] or
/// [`L3DiskCache::abort_write`] after the workers finish.
#[derive(Debug, Clone)]
pub struct L3WriteReservation {
    pub hash: u64,
    pub tmp_dir: PathBuf,
    pub planned_bytes: u64,
    pub already_cached: bool,
}

/// Validated entry returned to the scheduler on an L3 hit.
#[derive(Debug, Clone)]
pub struct L3ResolvedEntry {
    pub meta: L3EntryMeta,
    pub entry_dir: PathBuf,
}

/// Worker-side KV/state load plan for one L3 prefix restored at admission: load the listed
/// `(logical_block, physical_l1_block)` pairs from the entry's KV file (`kv.r0.bin` when
/// `kv_shared`, else `kv.r{rank}.bin`) and install the state blob (`state.r0.bin` when
/// `state_shared`, else `state.r{rank}.bin`) into dedicated prefix slot `state_slot`.
#[derive(Debug, Clone)]
pub struct L3LoadPlan {
    pub hash: u64,
    pub token_count: usize,
    pub n_blocks: usize,
    pub state_slot: i32,
    pub state_bytes: usize,
    pub kv_shared: bool,
    pub state_shared: bool,
    pub blocks: Vec<(u32, i32)>,
}

/// Worker-side save plan for one Endpoint checkpoint: export physical L1 blocks `blocks[0..]`
/// (logical block order) and the state snapshot in `state_slot` into `.tmp-<hash>/`, then write
/// `sum.r{rank}` (only rank 0 writes `kv.r0.bin`/`state.r0.bin`/`sum.r0` when shared). The
/// coordinator commits the staging dir after the step succeeds.
#[derive(Debug, Clone)]
pub struct L3SavePlan {
    pub hash: u64,
    pub token_count: usize,
    pub n_blocks: usize,
    pub state_slot: i32,
    pub kv_shared: bool,
    pub state_shared: bool,
    pub blocks: Vec<i32>,
}

/// Runtime L3 telemetry (mirrored into `/v1/1cat/status` and `/metrics`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct L3PrefixMetrics {
    pub entries: usize,
    pub bytes_used: u64,
    pub max_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub validate_failures: u64,
    pub writes: u64,
    pub write_bytes: u64,
    pub read_bytes: u64,
    pub evictions: u64,
    pub last_hit_ms: f64,
}

#[derive(Debug, Clone)]
struct EntrySlot {
    meta: L3EntryMeta,
    pinned: u32,
    /// One persistent shared-prefix checkpoint is protected from LRU eviction.
    shared_protected: bool,
}

const SHARED_PREFIX_MAGIC: &[u8; 8] = b"HY41SP01";
/// A multi-tail branch must be observed on at least two admissions before it is
/// promoted to the protected shared-prefix slot (avoids one-off fork churn).
const SHARED_PREFIX_MIN_OBSERVATIONS: u32 = 2;

fn shared_prefix_path(root: &Path) -> PathBuf {
    root.join("shared_prefix.bin")
}

fn read_shared_prefix(root: &Path) -> Option<u64> {
    let bytes = fs::read(shared_prefix_path(root)).ok()?;
    if bytes.len() != 16 || &bytes[..8] != SHARED_PREFIX_MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(bytes[8..16].try_into().ok()?))
}

#[derive(Debug, Clone)]
struct PendingWrite {
    planned_bytes: u64,
    tmp_dir: PathBuf,
    final_dir: PathBuf,
    token_count: usize,
    require_state: bool,
}

/// Persistent bounded L3 prefix cache (entry-granular, LRU, checksummed, restart-recoverable).
pub struct L3DiskCache {
    cfg: L3StoreConfig,
    entries: HashMap<u64, EntrySlot>,
    lru: BTreeMap<u64, u64>,
    tick: u64,
    used_bytes: u64,
    pending: HashMap<u64, PendingWrite>,
    /// Hash of the persistent shared-prefix checkpoint (if any); persisted in
    /// `shared_prefix.bin` so it survives restart and is replaced when the shared prefix changes.
    shared_protected: Option<u64>,
    /// Multi-tail shared-prefix hashes seen before their checkpoint is committed to L3.
    pending_shared: HashSet<u64>,
    /// Observation counts for repeated shared-branch boundaries.
    shared_branch_seen: HashMap<u64, u32>,
    /// Old protected entries that were pinned by an in-flight L3 load when replaced;
    /// they are removed automatically once their last pin drops.
    deferred_shared_evict: HashSet<u64>,
    metrics: L3PrefixMetrics,
}

impl L3DiskCache {
    /// Opens (or creates) the cache directory, recovers valid entries, cleans stale temp dirs and
    /// enforces `max_bytes` by LRU.
    pub fn open(cfg: L3StoreConfig) -> Result<Self> {
        if cfg.max_bytes == 0 || cfg.block_size == 0 || cfg.kv_block_bytes == 0 || cfg.n_ranks == 0
        {
            bail!("L3DiskCache::open: invalid geometry");
        }
        if cfg.kv_shared != cfg.state_shared {
            bail!("L3DiskCache::open: kv_shared and state_shared must be both true or both false");
        }
        let entries_dir = cfg.root.join("entries");
        fs::create_dir_all(&entries_dir)
            .with_context(|| format!("create L3 dir {}", entries_dir.display()))?;

        // Recover LRU ticks from index.bin when valid (meta scan is authoritative for entries).
        let index_ticks = read_index(&cfg.root).unwrap_or_default();

        let mut cache = Self {
            cfg,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            tick: 0,
            used_bytes: 0,
            pending: HashMap::new(),
            shared_protected: None,
            pending_shared: HashSet::new(),
            shared_branch_seen: HashMap::new(),
            deferred_shared_evict: HashSet::new(),
            metrics: L3PrefixMetrics::default(),
        };
        let mut found: Vec<L3EntryMeta> = Vec::new();
        for ent in fs::read_dir(&entries_dir)? {
            let ent = ent?;
            let name = ent.file_name().to_string_lossy().into_owned();
            let path = ent.path();
            if name.starts_with(".tmp-") || name.starts_with('.') {
                let _ = fs::remove_dir_all(&path);
                continue;
            }
            if !path.is_dir() {
                continue;
            }
            let ok = cache.read_and_check_meta(&path).ok().filter(|m| {
                format!("{:016x}", m.hash) == name
                    && m.block_size == cache.cfg.block_size as u64
                    && m.kv_block_bytes == cache.cfg.kv_block_bytes as u64
                    && m.n_ranks == cache.cfg.n_ranks as u64
                    && m.model_fp == cache.cfg.model_fp
            });
            match ok {
                Some(meta) => {
                    cache.remove_unused_rank_files(&path, &meta);
                    found.push(meta);
                }
                None => {
                    let _ = fs::remove_dir_all(&path);
                }
            }
        }
        // Stable LRU order: persisted index ticks when known, otherwise meta tick + hash.
        found.sort_by_key(|m| (index_ticks.get(&m.hash).copied().unwrap_or(m.lru_tick), m.hash));
        for mut meta in found {
            let tick = cache.bump_tick();
            meta.lru_tick = tick;
            let hash = meta.hash;
            cache.used_bytes = cache.used_bytes.saturating_add(meta.total_bytes());
            cache.entries.insert(
                hash,
                EntrySlot {
                    meta,
                    pinned: 0,
                    shared_protected: false,
                },
            );
            cache.lru.insert(tick, hash);
        }
        if let Some(hash) = read_shared_prefix(&cache.cfg.root) {
            if let Some(slot) = cache.entries.get_mut(&hash) {
                slot.shared_protected = true;
                cache.shared_protected = Some(hash);
            } else {
                let _ = fs::remove_file(shared_prefix_path(&cache.cfg.root));
            }
        }
        cache.enforce_cap();
        cache.persist_index();
        Ok(cache)
    }

    fn read_and_check_meta(&self, dir: &Path) -> Result<L3EntryMeta> {
        let meta = read_meta(dir)?;
        if meta.n_blocks == 0 || meta.token_count == 0 || meta.n_blocks > (1 << 24) {
            bail!("L3 meta invalid geometry");
        }
        if meta.token_count != meta.n_blocks * meta.block_size {
            bail!("L3 meta token_count/n_blocks mismatch");
        }
        let nr = meta.n_ranks as usize;
        let kv_len = meta.n_blocks * meta.kv_block_bytes;
        let kv_ranks = if meta.kv_shared { 1 } else { nr };
        let state_ranks = if meta.state_bytes == 0 {
            0
        } else if meta.state_shared {
            1
        } else {
            nr
        };
        for r in 0..kv_ranks {
            let p = l3_kv_rank_path(dir, r);
            let sz = fs::metadata(&p).with_context(|| format!("stat {}", p.display()))?.len();
            if sz != kv_len {
                bail!("L3 kv.r{r} size {sz} != expected {kv_len}");
            }
        }
        for r in 0..state_ranks {
            let p = l3_state_rank_path(dir, r);
            let sz = fs::metadata(&p)
                .with_context(|| format!("stat {}", p.display()))?
                .len();
            if sz != meta.state_bytes {
                bail!("L3 state.r{r} size {sz} != expected {}", meta.state_bytes);
            }
        }
        Ok(meta)
    }

    /// Removes rank files not referenced by a committed shared entry (stale files from a failed
    /// or replaced per-rank entry); legacy entries reference every rank file and keep all.
    fn remove_unused_rank_files(&self, dir: &Path, meta: &L3EntryMeta) {
        let kv_ranks = meta.kv_stored_ranks();
        let state_ranks = meta.state_stored_ranks();
        let sum_ranks = if meta.kv_shared && meta.state_shared {
            1
        } else {
            meta.n_ranks as usize
        };
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let path = ent.path();
            if !path.is_file() {
                continue;
            }
            let name = ent.file_name().to_string_lossy().into_owned();
            let keep = if name == "meta" {
                true
            } else {
                let rank_of = |prefix: &str, suffix: &str| {
                    name.strip_prefix(prefix)
                        .and_then(|s| s.strip_suffix(suffix))
                        .and_then(|s| s.parse::<usize>().ok())
                };
                if let Some(r) = rank_of("kv.r", ".bin") {
                    r < kv_ranks
                } else if let Some(r) = rank_of("state.r", ".bin") {
                    r < state_ranks
                } else if let Some(r) = rank_of("sum.r", "") {
                    r < sum_ranks
                } else {
                    false
                }
            };
            if !keep {
                let _ = fs::remove_file(&path);
            }
        }
    }

    #[inline]
    pub fn root(&self) -> &Path {
        &self.cfg.root
    }

    #[inline]
    pub fn config(&self) -> &L3StoreConfig {
        &self.cfg
    }

    #[inline]
    pub fn metrics(&self) -> L3PrefixMetrics {
        let mut m = self.metrics;
        m.entries = self.entries.len();
        m.bytes_used = self.used_bytes;
        m.max_bytes = self.cfg.max_bytes;
        m
    }

    #[inline]
    pub fn contains(&self, hash: u64) -> bool {
        self.entries.contains_key(&hash)
    }

    pub fn get_meta(&self, hash: u64) -> Option<&L3EntryMeta> {
        self.entries.get(&hash).map(|s| &s.meta)
    }

    #[inline]
    pub fn entries_len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }

    /// Refreshes LRU recency for `hash` (no-op when unknown).
    pub fn touch(&mut self, hash: u64) {
        let Some(old) = self.entries.get(&hash).map(|s| s.meta.lru_tick) else {
            return;
        };
        let tick = self.bump_tick();
        if let Some(slot) = self.entries.get_mut(&hash) {
            slot.meta.lru_tick = tick;
        }
        self.lru.remove(&old);
        self.lru.insert(tick, hash);
        self.persist_index();
    }

    /// Pins an entry so LRU eviction skips it (defensive; admission/commit are serial).
    pub fn pin(&mut self, hash: u64) -> bool {
        if let Some(s) = self.entries.get_mut(&hash) {
            s.pinned = s.pinned.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn unpin(&mut self, hash: u64) {
        let mut remove = false;
        if let Some(s) = self.entries.get_mut(&hash) {
            s.pinned = s.pinned.saturating_sub(1);
            remove = s.pinned == 0 && self.deferred_shared_evict.contains(&hash);
        }
        if remove {
            self.metrics.evictions = self.metrics.evictions.saturating_add(1);
            self.remove_entry(hash);
        }
    }

    /// Cheap index-only longest-prefix candidate lookup (no disk read, no LRU touch).
    pub fn lookup_candidate(&self, chain: &[u64], max_blocks: usize) -> Option<(usize, u64)> {
        let limit = max_blocks.min(chain.len());
        for b in (1..=limit).rev() {
            let hash = chain[b - 1];
            if let Some(slot) = self.entries.get(&hash)
                && slot.meta.n_blocks == b as u64
                && slot.meta.token_count == (b * self.cfg.block_size) as u64
            {
                return Some((b, hash));
            }
        }
        None
    }

    /// Validates every byte of `hash` against its metadata checksums (streaming), touches LRU
    /// and returns the metadata. Any mismatch deletes the entry and returns `Err`.
    pub fn validate(&mut self, hash: u64) -> Result<L3ResolvedEntry> {
        let t0 = Instant::now();
        let meta = match self.entries.get(&hash) {
            Some(s) => s.meta.clone(),
            None => {
                self.metrics.misses = self.metrics.misses.saturating_add(1);
                bail!("L3 entry {hash:016x} not indexed");
            }
        };
        let dir = l3_entry_dir(&self.cfg.root, hash);
        let nr = meta.n_ranks as usize;
        let kv_len = meta.n_blocks * meta.kv_block_bytes;
        let mut read_bytes = 0u64;
        // Shared entries read/validate ONE stored copy (rank 0); legacy entries validate every
        // rank file. `read_bytes` therefore counts bytes actually read from the tier.
        let kv_ranks = if meta.kv_shared { 1 } else { nr };
        let state_ranks = if meta.state_bytes == 0 {
            0
        } else if meta.state_shared {
            1
        } else {
            nr
        };
        for r in 0..kv_ranks {
            let p = l3_kv_rank_path(&dir, r);
            let ok = hash_file(&p, 0)
                .map(|(len, sum)| len == kv_len && sum == meta.kv_checksums[r])
                .unwrap_or(false);
            if !ok {
                self.invalidate(hash);
                bail!("L3 entry {hash:016x}: kv.r{r} checksum mismatch");
            }
            read_bytes += kv_len;
        }
        for r in 0..state_ranks {
            let p = l3_state_rank_path(&dir, r);
            let ok = hash_file(&p, 0)
                .map(|(len, sum)| len == meta.state_bytes && sum == meta.state_checksums[r])
                .unwrap_or(false);
            if !ok {
                self.invalidate(hash);
                bail!("L3 entry {hash:016x}: state.r{r} checksum mismatch");
            }
            read_bytes += meta.state_bytes;
        }
        self.metrics.hits = self.metrics.hits.saturating_add(1);
        self.metrics.read_bytes = self.metrics.read_bytes.saturating_add(read_bytes);
        self.metrics.last_hit_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.touch(hash);
        Ok(L3ResolvedEntry {
            meta,
            entry_dir: dir,
        })
    }

    fn invalidate(&mut self, hash: u64) {
        self.metrics.validate_failures = self.metrics.validate_failures.saturating_add(1);
        self.metrics.misses = self.metrics.misses.saturating_add(1);
        self.remove_entry(hash);
    }

    /// Counts one admission miss (no candidate found; validation failures count themselves).
    pub fn note_miss(&mut self) {
        self.metrics.misses = self.metrics.misses.saturating_add(1);
    }

    /// Removes an entry and its directory.
    pub fn remove_entry(&mut self, hash: u64) {
        let was_shared = self.shared_protected == Some(hash);
        self.deferred_shared_evict.remove(&hash);
        if let Some(slot) = self.entries.remove(&hash) {
            self.lru.remove(&slot.meta.lru_tick);
            self.used_bytes = self.used_bytes.saturating_sub(slot.meta.total_bytes());
            let _ = fs::remove_dir_all(l3_entry_dir(&self.cfg.root, hash));
            self.persist_index();
        }
        if was_shared {
            self.shared_protected = None;
            self.persist_shared_prefix();
        }
    }

    /// Hash of the persistent shared-prefix checkpoint currently protected from LRU eviction.
    pub fn shared_protected_hash(&self) -> Option<u64> {
        self.shared_protected
    }

    /// True when `hash` was observed as a true multi-tail shared-prefix boundary (or is the
    /// currently protected shared prefix). Warm requests with a short uncached tail may skip
    /// ordinary L3 endpoint writes on the first-token critical path, but always persist these.
    pub fn is_shared_save_candidate(&self, hash: u64) -> bool {
        self.shared_protected == Some(hash)
            || self.pending_shared.contains(&hash)
            || self.shared_branch_seen.contains_key(&hash)
    }

    /// Records a multi-tail shared-prefix branch boundary. The first entry that is already
    /// committed is promoted immediately; otherwise promotion happens when its checkpoint is
    /// committed. Promoting a different prefix automatically evicts the previous protected
    /// shared-prefix entry from the index and disk (and updates the restart manifest).
    pub fn note_shared_branch(&mut self, hash: u64) -> bool {
        if hash == 0 {
            return false;
        }
        let count = self.shared_branch_seen.entry(hash).or_insert(0);
        *count = count.saturating_add(1);
        let observations = *count;
        if self.shared_branch_seen.len() > 256 {
            self.shared_branch_seen
                .retain(|&h, &mut c| c >= SHARED_PREFIX_MIN_OBSERVATIONS || h == hash);
        }
        if observations < SHARED_PREFIX_MIN_OBSERVATIONS {
            return false;
        }
        if self.entries.contains_key(&hash) {
            self.promote_shared_prefix(hash, true);
            true
        } else {
            self.pending_shared.insert(hash);
            false
        }
    }

    fn promote_shared_prefix(&mut self, hash: u64, count_eviction: bool) {
        if !self.entries.contains_key(&hash) {
            self.pending_shared.insert(hash);
            return;
        }
        if self.shared_protected == Some(hash) {
            if let Some(slot) = self.entries.get_mut(&hash) {
                slot.shared_protected = true;
            }
            self.touch(hash);
            self.persist_shared_prefix();
            return;
        }
        let old = self.shared_protected.replace(hash);
        if let Some(slot) = self.entries.get_mut(&hash) {
            slot.shared_protected = true;
        }
        if let Some(old_hash) = old
            && old_hash != hash
        {
            let old_pinned = self.entries.get(&old_hash).is_some_and(|s| s.pinned > 0);
            if old_pinned {
                // An in-flight L3 load still needs the old file; demote it now and delete it
                // as soon as the last pin drops (never remove read-only data under the worker).
                if let Some(slot) = self.entries.get_mut(&old_hash) {
                    slot.shared_protected = false;
                }
                self.deferred_shared_evict.insert(old_hash);
            } else if let Some(old_slot) = self.entries.remove(&old_hash) {
                self.lru.remove(&old_slot.meta.lru_tick);
                self.used_bytes = self.used_bytes.saturating_sub(old_slot.meta.total_bytes());
                let _ = fs::remove_dir_all(l3_entry_dir(&self.cfg.root, old_hash));
                if count_eviction {
                    self.metrics.evictions = self.metrics.evictions.saturating_add(1);
                }
            }
        }
        self.touch(hash);
        self.persist_shared_prefix();
    }

    fn persist_shared_prefix(&self) {
        let dst = shared_prefix_path(&self.cfg.root);
        if let Some(hash) = self.shared_protected {
            let mut buf = [0u8; 16];
            buf[..8].copy_from_slice(SHARED_PREFIX_MAGIC);
            buf[8..].copy_from_slice(&hash.to_le_bytes());
            let tmp = self.cfg.root.join("shared_prefix.tmp");
            if let Ok(mut f) = File::create(&tmp)
                && f.write_all(&buf).is_ok()
            {
                let _ = fs::rename(&tmp, &dst);
            }
        } else {
            let _ = fs::remove_file(&dst);
        }
    }

    /// Reserves space for one entry, evicting LRU unpinned entries as needed. Returns a
    /// reservation whose `.tmp-<hash>` directory the workers write into; `already_cached` means a
    /// valid entry for `hash` already exists (workers need not write anything).
    pub fn begin_write(&mut self, req: &L3WriteRequest) -> Option<L3WriteReservation> {
        if req.hash == 0 || req.n_blocks == 0 || req.token_count == 0 {
            return None;
        }
        if let Some(slot) = self.entries.get(&req.hash) {
            let m = &slot.meta;
            if m.n_blocks == req.n_blocks as u64
                && m.token_count == req.token_count as u64
                && m.state_bytes <= req.state_bytes_est as u64
                && (!req.require_state || m.state_bytes > 0)
                && self.read_and_check_meta(&l3_entry_dir(&self.cfg.root, req.hash)).is_ok()
            {
                self.touch(req.hash);
                return Some(L3WriteReservation {
                    hash: req.hash,
                    tmp_dir: l3_tmp_dir(&self.cfg.root, req.hash),
                    planned_bytes: 0,
                    already_cached: true,
                });
            }
            self.remove_entry(req.hash);
        }
        if self.pending.contains_key(&req.hash) {
            return None;
        }
        let tmp_dir = l3_tmp_dir(&self.cfg.root, req.hash);
        let final_dir = l3_entry_dir(&self.cfg.root, req.hash);
        let planned = l3_entry_bytes_for(
            req.n_blocks as u64,
            self.cfg.kv_block_bytes as u64,
            self.cfg.n_ranks,
            req.state_bytes_est as u64,
            self.cfg.kv_shared,
            self.cfg.state_shared,
        );
        if planned > self.cfg.max_bytes || !self.evict_for(planned) {
            return None;
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        if fs::create_dir_all(&tmp_dir).is_err() {
            return None;
        }
        self.used_bytes += planned;
        self.pending.insert(
            req.hash,
            PendingWrite {
                planned_bytes: planned,
                tmp_dir: tmp_dir.clone(),
                final_dir,
                token_count: req.token_count,
                require_state: req.require_state,
            },
        );
        Some(L3WriteReservation {
            hash: req.hash,
            tmp_dir,
            planned_bytes: planned,
            already_cached: false,
        })
    }

    /// Commits a reservation once all ranks wrote their files + sums: validates the per-rank
    /// summaries, writes `meta` atomically and renames `.tmp-<hash>` into `entries/<hash16>`.
    pub fn commit_write(&mut self, hash: u64) -> Option<L3EntryMeta> {
        let pending = self.pending.remove(&hash)?;
        let res = self.finish_commit(hash, &pending);
        if res.is_none() {
            self.used_bytes = self.used_bytes.saturating_sub(pending.planned_bytes);
            let _ = fs::remove_dir_all(&pending.tmp_dir);
        }
        res
    }

    fn finish_commit(&mut self, hash: u64, pending: &PendingWrite) -> Option<L3EntryMeta> {
        let dir = &pending.tmp_dir;
        let nr = self.cfg.n_ranks;
        let kv_shared = self.cfg.kv_shared;
        let state_shared = self.cfg.state_shared;
        // Shared entries are staged by rank 0 only (`sum.r0`); legacy entries by every rank.
        let mut sums = Vec::with_capacity(if kv_shared { 1 } else { nr });
        sums.push(read_rank_sum(dir, 0).ok()?);
        if !kv_shared {
            for r in 1..nr {
                sums.push(read_rank_sum(dir, r).ok()?);
            }
        }
        let kv_len = sums[0].kv_len;
        let state_len = sums[0].state_len;
        if !kv_shared && sums.iter().any(|s| s.kv_len != kv_len) {
            return None;
        }
        if !state_shared && sums.iter().any(|s| s.state_len != state_len) {
            return None;
        }
        if kv_len == 0 || kv_len % self.cfg.kv_block_bytes as u64 != 0 {
            return None;
        }
        if pending.require_state && state_len == 0 {
            return None;
        }
        if state_shared && state_len == 0 {
            return None;
        }
        let n_blocks = kv_len / self.cfg.kv_block_bytes as u64;
        let actual = l3_entry_bytes_for(
            n_blocks,
            self.cfg.kv_block_bytes as u64,
            nr,
            state_len,
            kv_shared,
            state_shared,
        );
        if actual > self.cfg.max_bytes {
            return None;
        }
        let extra = actual.saturating_sub(pending.planned_bytes);
        if extra > 0
            && self.used_bytes + extra > self.cfg.max_bytes
            && !self.evict_for_excluding(extra, hash)
        {
            return None;
        }
        self.used_bytes = self
            .used_bytes
            .saturating_sub(pending.planned_bytes)
            .saturating_add(actual);
        let tick = self.bump_tick();
        let meta = L3EntryMeta {
            hash,
            token_count: pending.token_count as u64,
            n_blocks,
            block_size: self.cfg.block_size as u64,
            kv_block_bytes: self.cfg.kv_block_bytes as u64,
            n_ranks: nr as u64,
            state_bytes: state_len,
            model_fp: self.cfg.model_fp,
            lru_tick: tick,
            kv_shared,
            state_shared,
            kv_checksums: if kv_shared {
                vec![sums[0].kv_hash; nr]
            } else {
                sums.iter().map(|s| s.kv_hash).collect()
            },
            state_checksums: if state_shared {
                vec![sums[0].state_hash; nr]
            } else {
                sums.iter().map(|s| s.state_hash).collect()
            },
        };
        if meta.token_count != n_blocks * self.cfg.block_size as u64 {
            return None;
        }
        write_meta_atomic(dir, &meta).ok()?;
        if pending.final_dir.exists() {
            let _ = fs::remove_dir_all(&pending.final_dir);
        }
        fs::rename(dir, &pending.final_dir).ok()?;
        if let Some(old) = self.entries.remove(&hash) {
            self.lru.remove(&old.meta.lru_tick);
            self.used_bytes = self.used_bytes.saturating_sub(old.meta.total_bytes());
        }
        let pending_shared = self.pending_shared.remove(&hash);
        let keep_protected = pending_shared || self.shared_protected == Some(hash);
        self.entries.insert(
            hash,
            EntrySlot {
                meta: meta.clone(),
                pinned: 0,
                shared_protected: keep_protected,
            },
        );
        self.lru.insert(tick, hash);
        self.metrics.writes = self.metrics.writes.saturating_add(1);
        self.metrics.write_bytes = self.metrics.write_bytes.saturating_add(actual);
        if pending_shared {
            self.promote_shared_prefix(hash, true);
        }
        self.persist_index();
        Some(meta)
    }

    /// Aborts a reservation, removing the staging directory and releasing its bytes.
    pub fn abort_write(&mut self, hash: u64) {
        if let Some(p) = self.pending.remove(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(p.planned_bytes);
            let _ = fs::remove_dir_all(&p.tmp_dir);
            self.persist_index();
        }
    }

    fn evict_for(&mut self, need: u64) -> bool {
        if need > self.cfg.max_bytes || self.used_bytes + need <= self.cfg.max_bytes {
            return need <= self.cfg.max_bytes;
        }
        self.evict_for_excluding(need, 0)
    }

    fn evict_for_excluding(&mut self, need: u64, keep: u64) -> bool {
        loop {
            if self.used_bytes + need <= self.cfg.max_bytes {
                return true;
            }
            let victim = self.lru.iter().find_map(|(&tick, &hash)| {
                if hash == keep {
                    return None;
                }
                self.entries
                    .get(&hash)
                    .filter(|s| {
                        s.pinned == 0 && !s.shared_protected && !self.pending.contains_key(&hash)
                    })
                    .map(|_| (tick, hash))
            });
            let Some((tick, hash)) = victim else {
                return false;
            };
            self.lru.remove(&tick);
            if let Some(slot) = self.entries.remove(&hash) {
                self.used_bytes = self.used_bytes.saturating_sub(slot.meta.total_bytes());
                self.metrics.evictions = self.metrics.evictions.saturating_add(1);
                let _ = fs::remove_dir_all(l3_entry_dir(&self.cfg.root, hash));
            }
        }
    }

    fn enforce_cap(&mut self) {
        if !self.evict_for(0) {
            // Every remaining entry is pinned/shared-protected (not possible right after open).
            // First drop unprotected entries; only if a protected entry alone exceeds the cap
            // (e.g. cap was shrunk after restart) drop it too.
            let hashes: Vec<u64> = self.entries.keys().copied().collect();
            for &h in &hashes {
                if self.used_bytes <= self.cfg.max_bytes {
                    break;
                }
                if self
                    .entries
                    .get(&h)
                    .is_some_and(|s| s.pinned > 0 || s.shared_protected)
                {
                    continue;
                }
                self.remove_entry(h);
            }
            for h in hashes {
                if self.used_bytes <= self.cfg.max_bytes {
                    break;
                }
                self.remove_entry(h);
            }
        }
    }

    fn persist_index(&self) {
        let mut items: Vec<(u64, u64)> = self
            .entries
            .iter()
            .map(|(&h, s)| (s.meta.lru_tick, h))
            .collect();
        items.sort_unstable();
        let v = encode_index(&items);
        let tmp = self.cfg.root.join("index.tmp");
        let dst = self.cfg.root.join("index.bin");
        if let Ok(mut f) = File::create(&tmp)
            && f.write_all(&v).is_ok()
        {
            let _ = fs::rename(&tmp, &dst);
        }
    }
}

#[cfg(test)]
#[path = "l3_disk_tests.rs"]
mod tests;
