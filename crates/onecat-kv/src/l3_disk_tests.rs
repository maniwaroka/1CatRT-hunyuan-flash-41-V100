// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests for the persistent SSD L3 prefix cache (capacity/LRU/pin/checksums/recovery).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "onecat-l3-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const BS: usize = 4;
const KV_BYTES: usize = 64;
const NR: usize = 2;
const FP: u64 = 0xABCD_1234;

fn cfg(root: &Path, max_bytes: u64) -> L3StoreConfig {
    cfg_nr(root, max_bytes, NR, false)
}

fn cfg_nr(root: &Path, max_bytes: u64, n_ranks: usize, shared: bool) -> L3StoreConfig {
    L3StoreConfig {
        root: root.to_path_buf(),
        max_bytes,
        block_size: BS,
        kv_block_bytes: KV_BYTES,
        n_ranks,
        model_fp: FP,
        kv_shared: shared,
        state_shared: shared,
    }
}

fn entry_size(n_blocks: usize, state_bytes: usize) -> u64 {
    l3_entry_bytes(n_blocks as u64, KV_BYTES as u64, NR, state_bytes as u64)
}

/// Simulates the rank workers writing their KV + state files + sums into the staging dir.
fn write_staged(root: &Path, hash: u64, n_blocks: usize, state_per_rank: &[Vec<u8>]) -> Result<()> {
    let ranks: Vec<usize> = (0..NR).collect();
    write_staged_ranks(root, hash, n_blocks, state_per_rank, &ranks)
}

fn write_staged_ranks(
    root: &Path,
    hash: u64,
    n_blocks: usize,
    state_per_rank: &[Vec<u8>],
    ranks: &[usize],
) -> Result<()> {
    let dir = l3_tmp_dir(root, hash);
    for &r in ranks {
        let mut kv = Vec::with_capacity(n_blocks * KV_BYTES);
        for b in 0..n_blocks {
            let fill = (hash as u8).wrapping_add((b * 31 + r * 7) as u8);
            kv.extend(std::iter::repeat_n(fill, KV_BYTES));
        }
        fs::write(l3_kv_rank_path(&dir, r), &kv)?;
        let st = &state_per_rank[r];
        if !st.is_empty() {
            fs::write(l3_state_rank_path(&dir, r), st)?;
        }
        let sum = L3RankSum {
            kv_len: kv.len() as u64,
            kv_hash: xxh64(&kv, 0),
            state_len: st.len() as u64,
            state_hash: xxh64(st, 0),
        };
        write_rank_sum(&dir, r, &sum)?;
    }
    Ok(())
}

fn add_entry(
    cache: &mut L3DiskCache,
    root: &Path,
    hash: u64,
    n_blocks: usize,
    state_len: usize,
) -> bool {
    let req = L3WriteRequest {
        hash,
        token_count: n_blocks * BS,
        n_blocks,
        state_bytes_est: state_len,
        require_state: state_len > 0,
    };
    let Some(res) = cache.begin_write(&req) else {
        return false;
    };
    if res.already_cached {
        return true;
    }
    let state: Vec<Vec<u8>> = (0..NR)
        .map(|r| {
            (0..state_len)
                .map(|i| (hash as u8).wrapping_add((i + r * 13) as u8))
                .collect()
        })
        .collect();
    write_staged(root, hash, n_blocks, &state).unwrap();
    cache.commit_write(hash).is_some()
}

/// v2 shared-replica entry: only rank 0 writes `kv.r0.bin`/`state.r0.bin`/`sum.r0`.
fn add_shared_entry(
    cache: &mut L3DiskCache,
    root: &Path,
    hash: u64,
    n_blocks: usize,
    state_len: usize,
    nr: usize,
) -> bool {
    let req = L3WriteRequest {
        hash,
        token_count: n_blocks * BS,
        n_blocks,
        state_bytes_est: state_len,
        require_state: state_len > 0,
    };
    let Some(res) = cache.begin_write(&req) else {
        return false;
    };
    if res.already_cached {
        return true;
    }
    let state: Vec<Vec<u8>> = (0..nr)
        .map(|r| {
            (0..state_len)
                .map(|i| (hash as u8).wrapping_add((i + r * 13) as u8))
                .collect()
        })
        .collect();
    write_staged_ranks(root, hash, n_blocks, &state, &[0]).unwrap();
    cache.commit_write(hash).is_some()
}

/// Serializes a legacy v1 (flags=0) meta blob, as written before replica dedup.
fn legacy_meta_bytes(m: &L3EntryMeta) -> Vec<u8> {
    let nr = m.n_ranks as usize;
    let mut v = Vec::with_capacity(l3_meta_file_bytes(nr) as usize);
    let header: [u64; 11] = [
        L3_META_MAGIC,
        (L3_DISK_FORMAT_VERSION_LEGACY as u64) << 32,
        m.hash,
        m.token_count,
        m.n_blocks,
        m.block_size,
        m.kv_block_bytes,
        m.n_ranks,
        m.state_bytes,
        m.model_fp,
        m.lru_tick,
    ];
    for w in header {
        v.extend_from_slice(&w.to_le_bytes());
    }
    for i in 0..nr {
        v.extend_from_slice(&m.kv_checksums[i].to_le_bytes());
    }
    for i in 0..nr {
        v.extend_from_slice(&m.state_checksums[i].to_le_bytes());
    }
    let csum = xxh64(&v, 0);
    v.extend_from_slice(&csum.to_le_bytes());
    v
}

/// Pre-populates a committed legacy v1 entry (one KV/state/sum file per rank) on disk.
fn write_legacy_entry(
    root: &Path,
    hash: u64,
    n_blocks: usize,
    state_len: usize,
    nr: usize,
) -> L3EntryMeta {
    let dir = l3_entry_dir(root, hash);
    fs::create_dir_all(&dir).unwrap();
    let mut kv_checksums = Vec::with_capacity(nr);
    let mut state_checksums = Vec::with_capacity(nr);
    for r in 0..nr {
        let mut kv = Vec::with_capacity(n_blocks * KV_BYTES);
        for b in 0..n_blocks {
            let fill = (hash as u8).wrapping_add((b * 31 + r * 7) as u8);
            kv.extend(std::iter::repeat_n(fill, KV_BYTES));
        }
        let st: Vec<u8> = (0..state_len)
            .map(|i| (hash as u8).wrapping_add((i + r * 13) as u8))
            .collect();
        fs::write(l3_kv_rank_path(&dir, r), &kv).unwrap();
        fs::write(l3_state_rank_path(&dir, r), &st).unwrap();
        let sum = L3RankSum {
            kv_len: kv.len() as u64,
            kv_hash: xxh64(&kv, 0),
            state_len: st.len() as u64,
            state_hash: xxh64(&st, 0),
        };
        write_rank_sum(&dir, r, &sum).unwrap();
        kv_checksums.push(sum.kv_hash);
        state_checksums.push(sum.state_hash);
    }
    let meta = L3EntryMeta {
        hash,
        token_count: (n_blocks * BS) as u64,
        n_blocks: n_blocks as u64,
        block_size: BS as u64,
        kv_block_bytes: KV_BYTES as u64,
        n_ranks: nr as u64,
        state_bytes: state_len as u64,
        model_fp: FP,
        lru_tick: 1,
        kv_shared: false,
        state_shared: false,
        kv_checksums,
        state_checksums,
    };
    fs::write(dir.join("meta"), legacy_meta_bytes(&meta)).unwrap();
    meta
}

fn dir_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn xxh64_known_vectors_and_streaming_match() {
    assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
    assert_eq!(xxh64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
    assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
    let data: Vec<u8> = (0..1000u32).map(|i| (i * 37 + 11) as u8).collect();
    let one = xxh64(&data, 7);
    for split in [1usize, 7, 15, 31, 32, 33, 64, 255, 513] {
        let mut h = Xxh64::new(7);
        for chunk in data.chunks(split) {
            h.update(chunk);
        }
        assert_eq!(h.finish(), one, "split {split}");
    }
    // Seed sensitivity + file hashing helper.
    assert_ne!(xxh64(&data, 0), one);
    let tmp = TempRoot::new("hash");
    let p = tmp.path().join("blob");
    fs::write(&p, &data).unwrap();
    assert_eq!(hash_file(&p, 7).unwrap(), (data.len() as u64, one));
}

#[test]
fn write_commit_validate_and_restart_recovery() {
    let tmp = TempRoot::new("recover");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0x1111, 2, 16));
    assert_eq!(cache.entries_len(), 1);
    let meta = cache.get_meta(0x1111).unwrap().clone();
    assert_eq!(meta.token_count, 8);
    assert_eq!(meta.state_bytes, 16);
    assert_eq!(cache.used_bytes(), entry_size(2, 16));
    assert!(cache.used_bytes() <= c.max_bytes);

    let resolved = cache.validate(0x1111).unwrap();
    assert_eq!(resolved.meta, meta);
    assert_eq!(resolved.entry_dir, l3_entry_dir(tmp.path(), 0x1111));
    let m = cache.metrics();
    assert_eq!((m.hits, m.writes, m.entries), (1, 1, 1));
    assert_eq!(m.read_bytes, meta.payload_bytes());
    assert!(m.last_hit_ms >= 0.0);

    // Candidate lookup: longest matching boundary hash, token_count/n_blocks must agree.
    // The boundary hash for 2 blocks (8 tokens) sits at chain[1] (block index 1).
    let chain = [0xAAAAu64, 0x1111, 0xBBBB];
    assert_eq!(cache.lookup_candidate(&chain, 1), None);
    assert_eq!(cache.lookup_candidate(&chain, 2), Some((2, 0x1111)));
    assert_eq!(cache.lookup_candidate(&chain, 3), Some((2, 0x1111)));
    // A stored hash only matches at the exact block count it was saved with.
    assert_eq!(cache.lookup_candidate(&[0x1111], 3), None);

    // Reopen: entry + bytes recover from disk.
    drop(cache);
    let mut cache2 = L3DiskCache::open(c).unwrap();
    assert_eq!(cache2.entries_len(), 1);
    assert_eq!(cache2.used_bytes(), meta.total_bytes());
    assert!(cache2.validate(0x1111).is_ok());
}

#[test]
fn lru_eviction_respects_cap_and_pins() {
    let tmp = TempRoot::new("lru");
    let cap = entry_size(2, 8) * 2;
    let c = cfg(tmp.path(), cap);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 1, 2, 8));
    assert!(add_entry(&mut cache, tmp.path(), 2, 2, 8));
    assert_eq!(cache.entries_len(), 2);
    // Touch 1 so 2 is the LRU victim.
    cache.touch(1);
    assert!(add_entry(&mut cache, tmp.path(), 3, 2, 8));
    assert!(cache.contains(1));
    assert!(!cache.contains(2));
    assert!(cache.contains(3));
    assert_eq!(cache.entries_len(), 2);
    assert_eq!(cache.metrics().evictions, 1);
    assert!(cache.used_bytes() <= cap);
    assert!(!l3_entry_dir(tmp.path(), 2).exists());

    // Pinned entries are skipped by eviction: pin 1 and 3, adding 4 cannot evict them.
    assert!(cache.pin(1));
    assert!(cache.pin(3));
    assert!(!add_entry(&mut cache, tmp.path(), 4, 2, 8));
    assert!(cache.contains(1) && cache.contains(3));
    assert!(!cache.contains(4));
    assert_eq!(cache.entries_len(), 2);
    assert_eq!(cache.used_bytes(), cap);
    // Unpin 3 -> 4 evicts 3.
    cache.unpin(1);
    cache.unpin(3);
    cache.touch(1);
    assert!(add_entry(&mut cache, tmp.path(), 4, 2, 8));
    assert!(cache.contains(1) && cache.contains(4));
    assert!(!cache.contains(3));
}

#[test]
fn shared_prefix_entry_is_protected_replaced_and_restored() {
    let tmp = TempRoot::new("shared");
    let cap = entry_size(2, 8) * 3;
    let c = cfg(tmp.path(), cap);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0xA1, 2, 8));
    // One observation is not enough: a boundary must be seen shared multiple times.
    assert!(!cache.note_shared_branch(0xA1));
    assert!(cache.is_shared_save_candidate(0xA1));
    assert!(cache.note_shared_branch(0xA1));
    assert_eq!(cache.shared_protected_hash(), Some(0xA1));
    assert!(add_entry(&mut cache, tmp.path(), 0xB2, 2, 8));
    assert!(add_entry(&mut cache, tmp.path(), 0xC3, 2, 8));
    cache.touch(0xB2);
    assert!(add_entry(&mut cache, tmp.path(), 0xD4, 2, 8));
    assert!(cache.contains(0xA1));
    assert_eq!(cache.entries_len(), 3);
    assert!(cache.used_bytes() <= cap);

    // A shared boundary observed before its checkpoint commits becomes protected on commit
    // and automatically evicts the previous shared prefix entry.
    assert!(!cache.note_shared_branch(0xE5));
    assert!(!cache.note_shared_branch(0xE5));
    assert!(add_entry(&mut cache, tmp.path(), 0xE5, 2, 8));
    assert!(cache.contains(0xE5));
    assert_eq!(cache.shared_protected_hash(), Some(0xE5));
    assert!(!cache.contains(0xA1));
    assert!(!l3_entry_dir(tmp.path(), 0xA1).exists());
    assert!(cache.used_bytes() <= cap);
    drop(cache);

    // Protection survives restart via shared_prefix.bin and continued churn.
    let mut cache2 = L3DiskCache::open(c.clone()).unwrap();
    assert!(cache2.contains(0xE5));
    assert_eq!(cache2.shared_protected_hash(), Some(0xE5));
    for h in [0xF1u64, 0xF2, 0xF3, 0xF4] {
        let _ = add_entry(&mut cache2, tmp.path(), h, 2, 8);
        assert!(cache2.contains(0xE5));
        assert!(cache2.used_bytes() <= cap);
    }
    assert!(add_entry(&mut cache2, tmp.path(), 0xF6, 2, 8));
    assert!(cache2.contains(0xF6));

    // Shared prefix changed: promoting an existing entry replaces + removes the old one.
    assert!(!cache2.note_shared_branch(0xF6));
    assert!(cache2.note_shared_branch(0xF6));
    assert_eq!(cache2.shared_protected_hash(), Some(0xF6));
    assert!(!cache2.contains(0xE5));
    assert!(!l3_entry_dir(tmp.path(), 0xE5).exists());
    drop(cache2);

    let cache3 = L3DiskCache::open(c).unwrap();
    assert!(cache3.contains(0xF6));
    assert_eq!(cache3.shared_protected_hash(), Some(0xF6));
}

#[test]
fn replacing_protected_entry_defers_removal_while_old_is_pinned() {
    let tmp = TempRoot::new("shared_pin");
    let cap = entry_size(2, 8) * 3;
    let c = cfg(tmp.path(), cap);
    let mut cache = L3DiskCache::open(c).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0x11, 2, 8));
    assert!(!cache.note_shared_branch(0x11));
    assert!(cache.note_shared_branch(0x11));
    assert_eq!(cache.shared_protected_hash(), Some(0x11));
    assert!(cache.pin(0x11));
    assert!(add_entry(&mut cache, tmp.path(), 0x22, 2, 8));
    assert!(!cache.note_shared_branch(0x22));
    assert!(cache.note_shared_branch(0x22));
    assert_eq!(cache.shared_protected_hash(), Some(0x22));
    // In-flight restore still owns the old directory; do not unlink it under the worker.
    assert!(cache.contains(0x11));
    assert!(l3_entry_dir(tmp.path(), 0x11).exists());
    cache.unpin(0x11);
    assert!(!cache.contains(0x11));
    assert!(!l3_entry_dir(tmp.path(), 0x11).exists());
    assert!(cache.contains(0x22));
    assert!(cache.used_bytes() <= cap);
}

#[test]
fn corruption_fails_validation_and_removes_entry() {
    let tmp = TempRoot::new("corrupt");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0x2222, 2, 8));
    let kv0 = l3_kv_rank_path(&l3_entry_dir(tmp.path(), 0x2222), 0);
    let mut data = fs::read(&kv0).unwrap();
    data[5] ^= 0xFF;
    fs::write(&kv0, &data).unwrap();
    let err = cache.validate(0x2222).unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
    assert!(!cache.contains(0x2222));
    assert!(!l3_entry_dir(tmp.path(), 0x2222).exists());
    assert_eq!(cache.used_bytes(), 0);
    let m = cache.metrics();
    assert_eq!(m.validate_failures, 1);
    assert_eq!(m.misses, 1);
    // Re-adding the hash works after the corrupt entry was removed.
    assert!(add_entry(&mut cache, tmp.path(), 0x2222, 2, 8));

    // Corrupt state blob (rank 1) is also detected.
    let st1 = l3_state_rank_path(&l3_entry_dir(tmp.path(), 0x2222), 1);
    let mut s = fs::read(&st1).unwrap();
    s[0] ^= 0x55;
    fs::write(&st1, &s).unwrap();
    assert!(cache.validate(0x2222).is_err());
    assert!(!cache.contains(0x2222));
}

#[test]
fn abort_and_leftover_tmp_dirs_are_cleaned_on_restart() {
    let tmp = TempRoot::new("abort");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    let req = L3WriteRequest {
        hash: 0x3333,
        token_count: 2 * BS,
        n_blocks: 2,
        state_bytes_est: 8,
        require_state: true,
    };
    let res = cache.begin_write(&req).unwrap();
    // Worker wrote rank 0, then crashed before rank 1 sum.
    fs::write(l3_kv_rank_path(&res.tmp_dir, 0), vec![1u8; 2 * KV_BYTES]).unwrap();
    assert!(cache.used_bytes() > 0);
    cache.abort_write(0x3333);
    assert_eq!(cache.used_bytes(), 0);
    assert!(!res.tmp_dir.exists());

    // Leftover partial staging dir (e.g., power loss) is removed on open.
    let orphan = l3_tmp_dir(tmp.path(), 0x4444);
    fs::create_dir_all(&orphan).unwrap();
    fs::write(orphan.join("junk"), b"x").unwrap();
    let cache2 = L3DiskCache::open(c).unwrap();
    assert_eq!(cache2.entries_len(), 0);
    assert!(!orphan.exists());
}

#[test]
fn commit_without_complete_sums_aborts_cleanly() {
    let tmp = TempRoot::new("nosum");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c).unwrap();
    let req = L3WriteRequest {
        hash: 0x5555,
        token_count: 2 * BS,
        n_blocks: 2,
        state_bytes_est: 8,
        require_state: true,
    };
    let res = cache.begin_write(&req).unwrap();
    // Only rank 0 files/sum written; rank 1 missing.
    write_staged(tmp.path(), 0x5555, 2, &[vec![1; 8], vec![2; 8]]).unwrap();
    fs::remove_file(l3_sum_rank_path(&res.tmp_dir, 1)).unwrap();
    assert!(cache.commit_write(0x5555).is_none());
    assert!(!cache.contains(0x5555));
    assert_eq!(cache.used_bytes(), 0);
    assert!(!res.tmp_dir.exists());
    assert!(!l3_entry_dir(tmp.path(), 0x5555).exists());
}

#[test]
fn model_fingerprint_geometry_mismatch_and_index_corruption() {
    let tmp = TempRoot::new("fp");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0x6666, 2, 8));
    assert!(add_entry(&mut cache, tmp.path(), 0x7777, 2, 8));
    // Touch order: 0x6666 is most recent; make 0x7777 newest.
    cache.touch(0x7777);
    drop(cache);

    // Corrupt index.bin -> both entries still recover from meta files.
    fs::write(tmp.path().join("index.bin"), b"garbage").unwrap();
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert_eq!(cache.entries_len(), 2);
    assert!(cache.contains(0x6666) && cache.contains(0x7777));
    assert!(cache.validate(0x7777).is_ok());

    // Different model fingerprint rejects/removes all entries.
    drop(cache);
    let mut other = cfg(tmp.path(), 1 << 20);
    other.model_fp = FP ^ 1;
    let cache = L3DiskCache::open(other).unwrap();
    assert_eq!(cache.entries_len(), 0);
    assert_eq!(cache.used_bytes(), 0);
}

#[test]
fn oversized_entries_are_skipped_and_existing_entries_are_reused() {
    let tmp = TempRoot::new("cap");
    // Cap fits one entry of (2 blocks, 8 state bytes) but not two.
    let one = entry_size(2, 8);
    let c = cfg(tmp.path(), one + one / 2);
    let mut cache = L3DiskCache::open(c).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0x8888, 2, 8));
    let used = cache.used_bytes();
    // Already-cached request returns already_cached without writing or evicting.
    let r = cache
        .begin_write(&L3WriteRequest {
            hash: 0x8888,
            token_count: 2 * BS,
            n_blocks: 2,
            state_bytes_est: 8,
            require_state: true,
        })
        .unwrap();
    assert!(r.already_cached && r.planned_bytes == 0);
    assert_eq!(cache.used_bytes(), used);
    // Entry larger than the whole cap is refused.
    assert!(
        cache
            .begin_write(&L3WriteRequest {
                hash: 0x9999,
                token_count: 4 * BS,
                n_blocks: 4,
                state_bytes_est: 8,
                require_state: true,
            })
            .is_none()
    );
    assert_eq!(cache.used_bytes(), used);
}

#[test]
fn commit_replaces_planned_state_estimate_with_actual_bytes() {
    let tmp = TempRoot::new("actual");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c).unwrap();
    // Reserve with an over-estimate (4096) but write only 16 bytes of state.
    let req = L3WriteRequest {
        hash: 0xAAAA,
        token_count: 2 * BS,
        n_blocks: 2,
        state_bytes_est: 4096,
        require_state: true,
    };
    let _res = cache.begin_write(&req).unwrap();
    let state = vec![vec![7u8; 16], vec![9u8; 16]];
    write_staged(tmp.path(), 0xAAAA, 2, &state).unwrap();
    let meta = cache.commit_write(0xAAAA).unwrap();
    assert_eq!(meta.state_bytes, 16);
    assert_eq!(cache.used_bytes(), entry_size(2, 16));
    assert_eq!(cache.metrics().write_bytes, entry_size(2, 16));
    assert!(cache.validate(0xAAAA).is_ok());
}

#[test]
fn corrupt_meta_removes_entry_on_open() {
    let tmp = TempRoot::new("meta");
    let c = cfg(tmp.path(), 1 << 20);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_entry(&mut cache, tmp.path(), 0xBBBB, 2, 8));
    drop(cache);
    let meta = l3_entry_dir(tmp.path(), 0xBBBB).join("meta");
    let mut v = fs::read(&meta).unwrap();
    v[20] ^= 0xFF;
    fs::write(&meta, &v).unwrap();
    let cache = L3DiskCache::open(c).unwrap();
    assert_eq!(cache.entries_len(), 0);
    assert_eq!(cache.used_bytes(), 0);
    assert!(!l3_entry_dir(tmp.path(), 0xBBBB).exists());
}

#[test]
fn l3_pool_restore_reuses_l1_prefix_and_rolls_back_on_exhaustion() {
    use crate::block_pool::PagedKvPool;
    use crate::unified_radix::PrefixKey;

    let tokens: Vec<i32> = (0..64).map(|i| (i * 3) % 59 + 1).collect();
    let key3 = PrefixKey::from_tokens(&tokens[..48], 16);
    let keys = key3.as_slice();
    assert_eq!(keys.len(), 3);

    // Fresh restore of 3 blocks (prompt 49 tokens -> cached 48).
    let mut pool = PagedKvPool::new(8, 16, true);
    let free0 = pool.free_blocks();
    let (m, loads) = pool
        .register_sequence_with_l3_prefix_for_lora(1, keys, 49, 3, 0)
        .unwrap();
    assert_eq!((m.cached_tokens, m.cached_blocks), (48, 3));
    assert_eq!(loads.len(), 3);
    assert_eq!(
        loads.iter().map(|&(l, _)| l).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(pool.block_table(1).unwrap().len(), 3);
    assert!(pool.contains_prefix_hash(keys[2]));
    assert_eq!(pool.free_blocks(), free0 - 3);
    pool.free_sequence(1);
    assert_eq!(pool.free_blocks(), free0, "blocks return to the free list");

    // Populate the same prefix in L1 through the normal path.
    let mut pool = PagedKvPool::new(8, 16, true);
    let m = pool
        .register_sequence_with_key(2, &key3, 49, 3)
        .unwrap();
    assert_eq!(m.cached_tokens, 0);
    let mut slots = Vec::new();
    pool.ensure_slots_into(2, 0, 48, &mut slots).unwrap();
    assert_eq!(slots.len(), 48);
    pool.commit_prefix_blocks(2, &tokens[..48]);
    assert!(pool.contains_prefix_hash(keys[2]));
    // An L3 restore over a resident L1 prefix reuses every block: zero worker loads.
    let (m, loads) = pool
        .register_sequence_with_l3_prefix_for_lora(3, keys, 49, 3, 0)
        .unwrap();
    assert_eq!((m.cached_tokens, m.cached_blocks), (48, 3));
    assert!(loads.is_empty(), "resident L1 blocks need no disk load");
    assert_eq!(pool.block_table(3).unwrap().len(), 3);

    // Pool too small: allocation fails and rolls back every refcount/lock/radix mutation.
    let mut tiny = PagedKvPool::new(3, 16, true);
    let free_tiny = tiny.free_blocks();
    let err = tiny
        .register_sequence_with_l3_prefix_for_lora(9, keys, 49, 3, 0)
        .unwrap_err();
    assert!(err.to_string().contains("allocate"), "{err}");
    assert!(tiny.block_table(9).is_none());
    assert!(!tiny.contains_prefix_hash(keys[0]));
    assert_eq!(tiny.free_blocks(), free_tiny);
}

// ---------------------------------------------------------------------------
// v2 replica dedup (Hy4.1 TP4: KV blocks + IndexPool state are rank-identical)
// ---------------------------------------------------------------------------

#[test]
fn shared_entry_accounting_single_copy_validate_and_restart() {
    let tmp = TempRoot::new("shared");
    let nr = 4;
    let cap = 1 << 20;
    let c = cfg_nr(tmp.path(), cap, nr, true);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    let state_len = 16usize;
    let n_blocks = 8usize;
    assert!(add_shared_entry(&mut cache, tmp.path(), 0xAB01, n_blocks, state_len, nr));
    let meta = cache.get_meta(0xAB01).unwrap().clone();
    assert!(meta.kv_shared && meta.state_shared);
    assert_eq!(meta.kv_stored_ranks(), 1);
    assert_eq!(meta.state_stored_ranks(), 1);
    let expected = l3_entry_bytes_for(
        n_blocks as u64,
        KV_BYTES as u64,
        nr,
        state_len as u64,
        true,
        true,
    );
    assert_eq!(expected, l3_meta_file_bytes(nr) + n_blocks as u64 * KV_BYTES as u64 + state_len as u64 + L3_SUM_FILE_BYTES);
    assert_eq!(cache.used_bytes(), expected, "only one KV/state/sum copy is accounted");
    assert_eq!(meta.total_bytes(), expected);
    assert_eq!(meta.payload_bytes(), (n_blocks * KV_BYTES + state_len) as u64);
    // On disk: meta + kv.r0.bin + state.r0.bin + sum.r0 only.
    assert_eq!(
        dir_files(&l3_entry_dir(tmp.path(), 0xAB01)),
        vec!["kv.r0.bin", "meta", "state.r0.bin", "sum.r0"]
    );
    // Validation reads one shared copy.
    let r = cache.validate(0xAB01).unwrap();
    assert!(r.meta.kv_shared && r.meta.state_shared);
    let m = cache.metrics();
    assert_eq!((m.hits, m.writes, m.entries), (1, 1, 1));
    assert_eq!(m.read_bytes, (n_blocks * KV_BYTES + state_len) as u64);
    assert_eq!(m.write_bytes, expected);
    // Restart recovery keeps shared accounting/flags; stale rank files are cleaned.
    let dir = l3_entry_dir(tmp.path(), 0xAB01);
    fs::write(l3_kv_rank_path(&dir, 1), vec![7u8; n_blocks * KV_BYTES]).unwrap();
    fs::write(l3_state_rank_path(&dir, 2), vec![7u8; state_len]).unwrap();
    fs::write(l3_sum_rank_path(&dir, 3), vec![0u8; L3_SUM_FILE_BYTES as usize]).unwrap();
    drop(cache);
    let mut cache2 = L3DiskCache::open(c).unwrap();
    assert_eq!(cache2.entries_len(), 1);
    assert_eq!(cache2.used_bytes(), expected);
    assert_eq!(
        dir_files(&dir),
        vec!["kv.r0.bin", "meta", "state.r0.bin", "sum.r0"],
        "stale rank files removed on open for shared entries"
    );
    assert_eq!(cache2.validate(0xAB01).unwrap().meta, meta);
}

#[test]
fn legacy_four_file_entry_loads_with_new_and_shared_configs() {
    let tmp = TempRoot::new("legacy");
    let nr = 4;
    let n_blocks = 4usize;
    let state_len = 16usize;
    // Legacy v1 entry: 4 KV + 4 state + 4 sum files, meta version=1/flags=0.
    let legacy_meta = write_legacy_entry(tmp.path(), 0x11, n_blocks, state_len, nr);
    let legacy_bytes = l3_entry_bytes(n_blocks as u64, KV_BYTES as u64, nr, state_len as u64);
    assert_eq!(legacy_meta.total_bytes(), legacy_bytes);
    assert_eq!(legacy_meta.payload_bytes(), nr as u64 * (n_blocks * KV_BYTES + state_len) as u64);

    // New code with a shared config reads the legacy v1 entry (backward compatible).
    let c_shared = cfg_nr(tmp.path(), 1 << 20, nr, true);
    let mut cache = L3DiskCache::open(c_shared.clone()).unwrap();
    assert_eq!(cache.entries_len(), 1);
    assert_eq!(cache.used_bytes(), legacy_bytes);
    let got = cache.get_meta(0x11).unwrap().clone();
    assert_eq!(got, legacy_meta);
    assert!(!got.kv_shared && !got.state_shared);
    cache.validate(0x11).unwrap();
    assert_eq!(cache.metrics().read_bytes, nr as u64 * (n_blocks * KV_BYTES + state_len) as u64);

    // A shared-config begin_write for the same hash reuses the valid legacy entry.
    let req = L3WriteRequest {
        hash: 0x11,
        token_count: n_blocks * BS,
        n_blocks,
        state_bytes_est: state_len,
        require_state: true,
    };
    let res = cache.begin_write(&req).unwrap();
    assert!(res.already_cached && res.planned_bytes == 0);
    assert_eq!(cache.used_bytes(), legacy_bytes);
    // New entries in the same dir are written shared; LRU accounting mixes both formats.
    assert!(add_shared_entry(&mut cache, tmp.path(), 0x22, 8, state_len, nr));
    let shared_bytes = l3_entry_bytes_for(8, KV_BYTES as u64, nr, state_len as u64, true, true);
    assert_eq!(cache.used_bytes(), legacy_bytes + shared_bytes);
    assert_eq!(cache.entries_len(), 2);
    drop(cache);
    // Reopen with legacy (non-shared) config: both entries still load and validate.
    let c_legacy = cfg_nr(tmp.path(), 1 << 20, nr, false);
    let mut cache2 = L3DiskCache::open(c_legacy).unwrap();
    assert_eq!(cache2.entries_len(), 2);
    assert_eq!(cache2.used_bytes(), legacy_bytes + shared_bytes);
    cache2.validate(0x11).unwrap();
    cache2.validate(0x22).unwrap();
    // Legacy entry files remain intact (no cleanup of rank files for legacy entries).
    assert_eq!(
        dir_files(&l3_entry_dir(tmp.path(), 0x11)),
        vec![
            "kv.r0.bin", "kv.r1.bin", "kv.r2.bin", "kv.r3.bin", "meta", "state.r0.bin",
            "state.r1.bin", "state.r2.bin", "state.r3.bin", "sum.r0", "sum.r1", "sum.r2",
            "sum.r3"
        ]
    );
}

#[test]
fn shared_lru_and_cap_use_unique_bytes() {
    let tmp = TempRoot::new("shared-lru");
    let nr = 4;
    let n_blocks = 8usize;
    let state_len = 16usize;
    let one = l3_entry_bytes_for(n_blocks as u64, KV_BYTES as u64, nr, state_len as u64, true, true);
    // Cap fits two shared entries (legacy accounting would have counted 4x and fit none).
    let c = cfg_nr(tmp.path(), 2 * one + 100, nr, true);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_shared_entry(&mut cache, tmp.path(), 1, n_blocks, state_len, nr));
    assert!(add_shared_entry(&mut cache, tmp.path(), 2, n_blocks, state_len, nr));
    assert_eq!(cache.used_bytes(), 2 * one);
    cache.touch(1);
    assert!(add_shared_entry(&mut cache, tmp.path(), 3, n_blocks, state_len, nr));
    assert!(cache.contains(1) && !cache.contains(2) && cache.contains(3));
    assert_eq!(cache.entries_len(), 2);
    assert_eq!(cache.metrics().evictions, 1);
    assert!(cache.used_bytes() <= c.max_bytes);
    // Pinned shared entries are not evicted.
    assert!(cache.pin(1) && cache.pin(3));
    assert!(!add_shared_entry(&mut cache, tmp.path(), 4, n_blocks, state_len, nr));
    assert!(cache.contains(1) && cache.contains(3));
    // Entry larger than the cap is refused.
    assert!(!add_shared_entry(&mut cache, tmp.path(), 5, n_blocks * 16, state_len, nr));
    assert_eq!(cache.entries_len(), 2);
}

#[test]
fn shared_corruption_missing_files_and_leader_sum_guard() {
    let tmp = TempRoot::new("shared-corrupt");
    let nr = 4;
    let n_blocks = 8usize;
    let state_len = 16usize;
    let c = cfg_nr(tmp.path(), 1 << 20, nr, true);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    assert!(add_shared_entry(&mut cache, tmp.path(), 0x3333, n_blocks, state_len, nr));
    let dir = l3_entry_dir(tmp.path(), 0x3333);
    // Corrupt shared KV -> validation fails, entry removed.
    let kv0 = l3_kv_rank_path(&dir, 0);
    let mut data = fs::read(&kv0).unwrap();
    data[5] ^= 0xFF;
    fs::write(&kv0, &data).unwrap();
    assert!(cache.validate(0x3333).is_err());
    assert!(!cache.contains(0x3333));
    assert!(!dir.exists());
    assert_eq!(cache.metrics().validate_failures, 1);
    assert_eq!(cache.used_bytes(), 0);
    // Re-add; corrupt shared state -> validation fails too.
    assert!(add_shared_entry(&mut cache, tmp.path(), 0x3333, n_blocks, state_len, nr));
    let st0 = l3_state_rank_path(&dir, 0);
    let mut s = fs::read(&st0).unwrap();
    s[0] ^= 0x55;
    fs::write(&st0, &s).unwrap();
    assert!(cache.validate(0x3333).is_err());
    assert_eq!(cache.metrics().validate_failures, 2);
    assert_eq!(cache.used_bytes(), 0);
    // Shared entry staged without sum.r0 never commits (leader sum guard).
    assert!(add_shared_entry(&mut cache, tmp.path(), 0x4444, n_blocks, state_len, nr));
    drop(cache);
    // Remove the shared KV file -> open drops the entry.
    fs::remove_file(l3_kv_rank_path(&l3_entry_dir(tmp.path(), 0x4444), 0)).unwrap();
    let mut cache2 = L3DiskCache::open(c.clone()).unwrap();
    assert_eq!(cache2.entries_len(), 0);
    assert_eq!(cache2.used_bytes(), 0);

    // begin_write shared, leader KV/state present but sum.r0 missing -> commit drops cleanly.
    let req = L3WriteRequest {
        hash: 0x5555,
        token_count: n_blocks * BS,
        n_blocks,
        state_bytes_est: state_len,
        require_state: true,
    };
    let res = cache2.begin_write(&req).unwrap();
    let state = vec![vec![9u8; state_len]; nr];
    write_staged_ranks(tmp.path(), 0x5555, n_blocks, &state, &[0]).unwrap();
    fs::remove_file(l3_sum_rank_path(&res.tmp_dir, 0)).unwrap();
    assert!(cache2.commit_write(0x5555).is_none());
    assert!(!cache2.contains(0x5555));
    assert_eq!(cache2.used_bytes(), 0);
    assert!(!res.tmp_dir.exists());
    assert!(!l3_entry_dir(tmp.path(), 0x5555).exists());
}


#[test]
fn chain_boundaries_share_one_kv_copy_and_rebuild_on_restart() {
    let tmp = TempRoot::new("chain");
    let cap = entry_size(4, 8) + 64 * 1024;
    let c = cfg_nr(tmp.path(), cap, NR, true);
    let mut cache = L3DiskCache::open(c.clone()).unwrap();
    let entry = 0x77u64;
    let state = vec![0xABu8; 8];
    let n_blocks = 4usize;
    assert!(
        cache
            .begin_write(&L3WriteRequest {
                hash: entry,
                token_count: n_blocks * BS,
                n_blocks,
                state_bytes_est: state.len(),
                require_state: true,
            })
            .is_some()
    );
    let dir = l3_tmp_dir(tmp.path(), entry);
    // Full KV bytes: simple deterministic pattern.
    let mut kv = Vec::with_capacity(n_blocks * KV_BYTES);
    for b in 0..n_blocks {
        kv.extend(std::iter::repeat_n((0x40u8).wrapping_add(b as u8), KV_BYTES));
    }
    fs::write(l3_kv_rank_path(&dir, 0), &kv).unwrap();
    fs::write(l3_state_rank_path(&dir, 0), &state).unwrap();
    // Chain boundary at 2 blocks (BS=4 -> 8 tokens): only state is stored; KV is the prefix of
    // the parent entry's KV file.
    let boundary_hash = 0x88u64;
    let boundary_state = vec![0xCDu8; 12];
    let prefix_bytes = 2 * KV_BYTES;
    let kv_prefix_hash = xxh64(&kv[..prefix_bytes], 0);
    let rec = L3ChainBoundary {
        hash: boundary_hash,
        token_count: (2 * BS) as u64,
        n_blocks: 2,
        state_offset: 0,
        state_len: boundary_state.len() as u64,
        state_hash: xxh64(&boundary_state, 0),
        kv_prefix_hash,
    };
    let manifest = encode_chain_manifest(&[rec]);
    fs::write(dir.join(L3_CHAIN_STATES_FILE), &boundary_state).unwrap();
    fs::write(dir.join(L3_CHAIN_MANIFEST_FILE), &manifest).unwrap();
    let sum = L3RankSum {
        kv_len: kv.len() as u64,
        kv_hash: xxh64(&kv, 0),
        state_len: state.len() as u64,
        state_hash: xxh64(&state, 0),
    };
    write_rank_sum(&dir, 0, &sum).unwrap();
    let meta = cache.commit_write(entry).unwrap();
    assert_eq!(meta.n_blocks, 4);
    assert!(cache.contains(entry));
    assert!(cache.contains(boundary_hash));
    let expected_bytes = l3_entry_bytes_for(4, KV_BYTES as u64, NR, 8, true, true)
        + manifest.len() as u64
        + boundary_state.len() as u64;
    assert_eq!(cache.used_bytes(), expected_bytes);
    // A prompt sharing only the first 2 blocks hits the chain boundary; KV is read from the
    // parent's single KV file and state from chain_states.bin.
    let chain: Vec<u64> = vec![0, boundary_hash, 0, 0, 0];
    assert_eq!(cache.lookup_candidate(&chain, 5), Some((2, boundary_hash)));
    let resolved = cache.validate(boundary_hash).unwrap();
    assert!(resolved.chain);
    assert_eq!(resolved.entry_hash, entry);
    assert_eq!(resolved.meta.n_blocks, 2);
    assert_eq!(resolved.meta.token_count, (2 * BS) as u64);
    assert_eq!(resolved.state_offset, 0);
    assert!(resolved.state_path.ends_with(L3_CHAIN_STATES_FILE));
    // Chain index and accounting survive close/reopen.
    drop(cache);
    let mut cache2 = L3DiskCache::open(c).unwrap();
    assert!(cache2.contains(entry));
    assert!(cache2.contains(boundary_hash));
    assert_eq!(cache2.lookup_candidate(&chain, 5), Some((2, boundary_hash)));
    let resolved2 = cache2.validate(boundary_hash).unwrap();
    assert!(resolved2.chain);
    // Removing the parent removes the chain boundary too.
    cache2.remove_entry(entry);
    assert!(!cache2.contains(entry));
    assert!(!cache2.contains(boundary_hash));
}
