// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — On-disk format, checksums and path helpers for the persistent SSD L3 prefix cache.
//
// Layout under `<root>/` (format v2; v1 legacy entries remain readable):
//   entries/<hash16>/meta            self-checksummed metadata (magic/version+flags/model fp)
//   entries/<hash16>/kv.r{rank}.bin  [n_blocks][kv_block_bytes] per stored rank
//                                    (v2 shared: only `kv.r0.bin`, all TP ranks read it)
//   entries/<hash16>/state.r{rank}.bin hybrid state blob per stored rank (optional, state_bytes>0)
//                                    (v2 shared: only `state.r0.bin`)
//   entries/<hash16>/sum.r{rank}     leader/rank length+xxh64 summary written by the worker
//                                    (v2 shared: only `sum.r0`, checked by the coordinator)
//   entries/.tmp-<hash16>/           worker staging dir (renamed by the coordinator on commit)
//   index.bin                        compact LRU tick table (+checksum), rebuilt if missing
//
// v2 header word 1 packs `(version << 32) | flags`: bit0 = `kv_shared` (single stored KV file
// for rank-identical TP replicas, e.g. Hy4.1 TP4), bit1 = `state_shared` (single stored state
// blob). Legacy v1 entries have flags=0 and store one KV/state/sum file per rank. Checksum
// arrays stay `n_ranks` long; shared artifacts repeat the leader checksum so both versions use
// the same meta size and validation code can address any rank index.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub const L3_DISK_FORMAT_VERSION: u32 = 2;
/// Legacy per-rank layout (one `kv.r{rank}.bin`/`state.r{rank}.bin`/`sum.r{rank}` per TP rank).
pub const L3_DISK_FORMAT_VERSION_LEGACY: u32 = 1;
/// v2 meta flags in the low 32 bits of header word 1.
pub const L3_FLAG_KV_SHARED: u32 = 1 << 0;
pub const L3_FLAG_STATE_SHARED: u32 = 1 << 1;
pub(crate) const L3_META_MAGIC: u64 = 0x4C33_4D45_5441_0001;
pub(crate) const L3_SUM_MAGIC: u64 = 0x4C33_5355_4D00_0001;
pub(crate) const L3_INDEX_MAGIC: u64 = 0x4C33_494E_4458_0001;
/// Fixed summary file size: magic + kv_len + kv_hash + state_len + state_hash + checksum.
pub const L3_SUM_FILE_BYTES: u64 = 6 * 8;
const XXH_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH_P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn xxh_round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(XXH_P2))
        .rotate_left(31)
        .wrapping_mul(XXH_P1)
}

#[inline]
fn xxh_merge(acc: u64, val: u64) -> u64 {
    (acc ^ xxh_round(0, val))
        .wrapping_mul(XXH_P1)
        .wrapping_add(XXH_P4)
}

#[inline]
pub(crate) fn read_u64_le(b: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    u64::from_le_bytes(a)
}

#[inline]
pub(crate) fn read_u32_le(b: &[u8]) -> u32 {
    let mut a = [0u8; 4];
    a.copy_from_slice(&b[..4]);
    u32::from_le_bytes(a)
}

/// Streaming xxHash64 (entry payload / metadata / index checksums).
#[derive(Debug, Clone)]
pub struct Xxh64 {
    seed: u64,
    total: u64,
    acc: [u64; 4],
    buf: [u8; 32],
    buf_len: usize,
}

impl Xxh64 {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            total: 0,
            acc: [
                seed.wrapping_add(XXH_P1).wrapping_add(XXH_P2),
                seed.wrapping_add(XXH_P2),
                seed,
                seed.wrapping_sub(XXH_P1),
            ],
            buf: [0u8; 32],
            buf_len: 0,
        }
    }

    fn consume(&mut self, block: &[u8]) {
        for i in 0..4 {
            self.acc[i] = xxh_round(self.acc[i], read_u64_le(&block[i * 8..]));
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut data = data;
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len + data.len() < 32 {
            self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
            self.buf_len += data.len();
            return;
        }
        if self.buf_len > 0 {
            let need = 32 - self.buf_len;
            self.buf[self.buf_len..].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.consume(&block);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 32 {
            self.consume(&data[..32]);
            data = &data[32..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finish(&self) -> u64 {
        let mut h = if self.total >= 32 {
            let a = self.acc;
            let mut h = a[0]
                .rotate_left(1)
                .wrapping_add(a[1].rotate_left(7))
                .wrapping_add(a[2].rotate_left(12))
                .wrapping_add(a[3].rotate_left(18));
            h = xxh_merge(h, a[0]);
            h = xxh_merge(h, a[1]);
            h = xxh_merge(h, a[2]);
            xxh_merge(h, a[3])
        } else {
            self.seed.wrapping_add(XXH_P5)
        };
        h = h.wrapping_add(self.total);
        let mut d = &self.buf[..self.buf_len];
        while d.len() >= 8 {
            h ^= xxh_round(0, read_u64_le(d));
            h = h.rotate_left(27).wrapping_mul(XXH_P1).wrapping_add(XXH_P4);
            d = &d[8..];
        }
        if d.len() >= 4 {
            h ^= (read_u32_le(d) as u64).wrapping_mul(XXH_P1);
            h = h.rotate_left(23).wrapping_mul(XXH_P2).wrapping_add(XXH_P3);
            d = &d[4..];
        }
        for &b in d {
            h ^= (b as u64).wrapping_mul(XXH_P5);
            h = h.rotate_left(11).wrapping_mul(XXH_P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(XXH_P2);
        h ^= h >> 29;
        h = h.wrapping_mul(XXH_P3);
        h ^= h >> 32;
        h
    }
}

/// One-shot xxHash64.
#[inline]
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    let mut h = Xxh64::new(seed);
    h.update(data);
    h.finish()
}

/// Streams a file into xxHash64 and returns `(bytes_len, hash)`.
pub fn hash_file(path: &Path, seed: u64) -> Result<(u64, u64)> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Xxh64::new(seed);
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, h.finish()))
}

/// Entry metadata persisted as `entries/<hash16>/meta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L3EntryMeta {
    pub hash: u64,
    pub token_count: u64,
    pub n_blocks: u64,
    pub block_size: u64,
    pub kv_block_bytes: u64,
    pub n_ranks: u64,
    pub state_bytes: u64,
    pub model_fp: u64,
    pub lru_tick: u64,
    /// v2: one stored KV file (`kv.r0.bin`) shared by all rank-identical TP replicas.
    pub kv_shared: bool,
    /// v2: one stored state blob (`state.r0.bin`) shared by all rank-identical TP replicas.
    pub state_shared: bool,
    pub kv_checksums: Vec<u64>,
    pub state_checksums: Vec<u64>,
}

/// Per-rank summary written by a worker after its data files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct L3RankSum {
    pub kv_len: u64,
    pub kv_hash: u64,
    pub state_len: u64,
    pub state_hash: u64,
}

/// Accounting bytes of one entry (meta + all rank data + sum files; inode overhead excluded).
#[inline]
pub fn l3_meta_file_bytes(n_ranks: usize) -> u64 {
    ((12 + 2 * n_ranks) * 8) as u64
}

/// Legacy/v1 accounting: meta + one KV/state/sum set per rank.
#[inline]
pub fn l3_entry_bytes(n_blocks: u64, kv_block_bytes: u64, n_ranks: usize, state_bytes: u64) -> u64 {
    l3_entry_bytes_for(n_blocks, kv_block_bytes, n_ranks, state_bytes, false, false)
}

/// v2 accounting: stored bytes of a shared-replica entry.
/// - `kv_shared`: one `kv.r0.bin` instead of `n_ranks` files.
/// - `state_shared`: one `state.r0.bin` instead of `n_ranks` files (when `state_bytes > 0`).
/// - Sizes: one `sum.r0` when both artifacts are shared, otherwise one sum file per rank.
/// This is the number used by LRU accounting/eviction and equals the on-disk payload+meta+sum
/// bytes of a committed entry (directory inodes excluded).
#[inline]
pub fn l3_entry_bytes_for(
    n_blocks: u64,
    kv_block_bytes: u64,
    n_ranks: usize,
    state_bytes: u64,
    kv_shared: bool,
    state_shared: bool,
) -> u64 {
    let nr = n_ranks as u64;
    let kv_ranks = if kv_shared { 1 } else { nr };
    let state_ranks = if state_bytes == 0 {
        0
    } else if state_shared {
        1
    } else {
        nr
    };
    let both_shared = kv_shared && state_shared && state_bytes > 0;
    let sum_files = if both_shared { 1 } else { nr };
    l3_meta_file_bytes(n_ranks)
        + kv_ranks * n_blocks * kv_block_bytes
        + state_ranks * state_bytes
        + sum_files * L3_SUM_FILE_BYTES
}

impl L3EntryMeta {
    #[inline]
    pub fn kv_stored_ranks(&self) -> usize {
        if self.kv_shared { 1 } else { self.n_ranks as usize }
    }
    #[inline]
    pub fn state_stored_ranks(&self) -> usize {
        if self.state_bytes == 0 {
            0
        } else if self.state_shared {
            1
        } else {
            self.n_ranks as usize
        }
    }
    #[inline]
    pub fn total_bytes(&self) -> u64 {
        l3_entry_bytes_for(
            self.n_blocks,
            self.kv_block_bytes,
            self.n_ranks as usize,
            self.state_bytes,
            self.kv_shared,
            self.state_shared,
        )
    }
    #[inline]
    pub fn payload_bytes(&self) -> u64 {
        self.kv_stored_ranks() as u64 * self.n_blocks * self.kv_block_bytes
            + self.state_stored_ranks() as u64 * self.state_bytes
    }
    #[inline]
    pub fn token_count(&self) -> usize {
        self.token_count as usize
    }
}

/// Root directory of one entry (`<root>/entries/<hash16>`).
pub fn l3_entry_dir(root: &Path, hash: u64) -> PathBuf {
    root.join("entries").join(format!("{hash:016x}"))
}

/// Staging directory workers write before the coordinator commits it.
pub fn l3_tmp_dir(root: &Path, hash: u64) -> PathBuf {
    root.join("entries").join(format!(".tmp-{hash:016x}"))
}

pub fn l3_kv_rank_path(dir: &Path, rank: usize) -> PathBuf {
    dir.join(format!("kv.r{rank}.bin"))
}

pub fn l3_state_rank_path(dir: &Path, rank: usize) -> PathBuf {
    dir.join(format!("state.r{rank}.bin"))
}

pub fn l3_sum_rank_path(dir: &Path, rank: usize) -> PathBuf {
    dir.join(format!("sum.r{rank}"))
}

/// Writes one rank's `sum.r{rank}` summary (worker side).
pub fn write_rank_sum(dir: &Path, rank: usize, sum: &L3RankSum) -> Result<()> {
    let mut v = Vec::with_capacity(L3_SUM_FILE_BYTES as usize);
    for word in [
        L3_SUM_MAGIC,
        sum.kv_len,
        sum.kv_hash,
        sum.state_len,
        sum.state_hash,
    ] {
        v.extend_from_slice(&word.to_le_bytes());
    }
    let csum = xxh64(&v, 0);
    v.extend_from_slice(&csum.to_le_bytes());
    let path = l3_sum_rank_path(dir, rank);
    let tmp = dir.join(format!(".sum.r{rank}.tmp"));
    fs::write(&tmp, &v).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, &path).with_context(|| format!("rename {}", path.display()))
}

/// Reads and validates one rank's `sum.r{rank}` summary (coordinator side).
pub fn read_rank_sum(dir: &Path, rank: usize) -> Result<L3RankSum> {
    let path = l3_sum_rank_path(dir, rank);
    let v = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    if v.len() != L3_SUM_FILE_BYTES as usize {
        bail!("L3 sum {}: bad length {}", path.display(), v.len());
    }
    let body = &v[..v.len() - 8];
    if read_u64_le(body) != L3_SUM_MAGIC {
        bail!("L3 sum {}: bad magic", path.display());
    }
    if xxh64(body, 0) != read_u64_le(&v[v.len() - 8..]) {
        bail!("L3 sum {}: checksum mismatch", path.display());
    }
    Ok(L3RankSum {
        kv_len: read_u64_le(&body[8..]),
        kv_hash: read_u64_le(&body[16..]),
        state_len: read_u64_le(&body[24..]),
        state_hash: read_u64_le(&body[32..]),
    })
}

pub(crate) fn serialize_meta(m: &L3EntryMeta) -> Vec<u8> {
    let nr = m.n_ranks as usize;
    let mut v = Vec::with_capacity(l3_meta_file_bytes(nr) as usize);
    let mut flags = 0u32;
    if m.kv_shared {
        flags |= L3_FLAG_KV_SHARED;
    }
    if m.state_shared {
        flags |= L3_FLAG_STATE_SHARED;
    }
    let header: [u64; 11] = [
        L3_META_MAGIC,
        ((L3_DISK_FORMAT_VERSION as u64) << 32) | u64::from(flags),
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
        v.extend_from_slice(&m.kv_checksums.get(i).copied().unwrap_or(0).to_le_bytes());
    }
    for i in 0..nr {
        v.extend_from_slice(&m.state_checksums.get(i).copied().unwrap_or(0).to_le_bytes());
    }
    let csum = xxh64(&v, 0);
    v.extend_from_slice(&csum.to_le_bytes());
    v
}

pub(crate) fn parse_meta(v: &[u8]) -> Result<L3EntryMeta> {
    if v.len() < l3_meta_file_bytes(1) as usize {
        bail!("L3 meta too short ({} bytes)", v.len());
    }
    let body = &v[..v.len() - 8];
    if xxh64(body, 0) != read_u64_le(&v[v.len() - 8..]) {
        bail!("L3 meta checksum mismatch");
    }
    if read_u64_le(&body[..8]) != L3_META_MAGIC {
        bail!("L3 meta bad magic");
    }
    let word1 = read_u64_le(&body[8..16]);
    let ver = (word1 >> 32) as u32;
    let flags = (word1 & 0xFFFF_FFFF) as u32;
    if ver != L3_DISK_FORMAT_VERSION && ver != L3_DISK_FORMAT_VERSION_LEGACY {
        bail!("L3 meta unsupported version {ver}");
    }
    if ver == L3_DISK_FORMAT_VERSION_LEGACY && flags != 0 {
        bail!("L3 legacy meta with non-zero flags {flags:#x}");
    }
    if flags & !(L3_FLAG_KV_SHARED | L3_FLAG_STATE_SHARED) != 0 {
        bail!("L3 meta unknown flags {flags:#x}");
    }
    let n_ranks = read_u64_le(&body[56..64]) as usize;
    if n_ranks == 0 || n_ranks > 64 || v.len() != l3_meta_file_bytes(n_ranks) as usize {
        bail!("L3 meta bad n_ranks {n_ranks}");
    }
    let base = 88;
    let mut kv_checksums = Vec::with_capacity(n_ranks);
    let mut state_checksums = Vec::with_capacity(n_ranks);
    for i in 0..n_ranks {
        kv_checksums.push(read_u64_le(&body[base + i * 8..]));
    }
    for i in 0..n_ranks {
        state_checksums.push(read_u64_le(&body[base + n_ranks * 8 + i * 8..]));
    }
    let kv_shared = flags & L3_FLAG_KV_SHARED != 0;
    let state_shared = flags & L3_FLAG_STATE_SHARED != 0;
    let state_bytes = read_u64_le(&body[64..72]);
    if state_shared && state_bytes == 0 {
        bail!("L3 meta state_shared with zero state_bytes");
    }
    if kv_shared != state_shared {
        bail!("L3 meta unsupported mixed shared flags (kv_shared={kv_shared}, state_shared={state_shared})");
    }
    Ok(L3EntryMeta {
        hash: read_u64_le(&body[16..24]),
        token_count: read_u64_le(&body[24..32]),
        n_blocks: read_u64_le(&body[32..40]),
        block_size: read_u64_le(&body[40..48]),
        kv_block_bytes: read_u64_le(&body[48..56]),
        n_ranks: n_ranks as u64,
        state_bytes,
        model_fp: read_u64_le(&body[72..80]),
        lru_tick: read_u64_le(&body[80..88]),
        kv_shared,
        state_shared,
        kv_checksums,
        state_checksums,
    })
}

pub(crate) fn meta_path(dir: &Path) -> PathBuf {
    dir.join("meta")
}

pub(crate) fn write_meta_atomic(dir: &Path, meta: &L3EntryMeta) -> Result<()> {
    let bytes = serialize_meta(meta);
    let tmp = dir.join(".meta.tmp");
    let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(&bytes)?;
    f.sync_data().ok();
    fs::rename(&tmp, meta_path(dir)).with_context(|| format!("rename meta in {}", dir.display()))
}

pub(crate) fn read_meta(dir: &Path) -> Result<L3EntryMeta> {
    let v = fs::read(meta_path(dir)).with_context(|| format!("read meta {}", dir.display()))?;
    parse_meta(&v)
}

/// Encodes the LRU tick table (`index.bin`).
pub(crate) fn encode_index(items: &[(u64, u64)]) -> Vec<u8> {
    let mut v = Vec::with_capacity(24 + items.len() * 16 + 8);
    v.extend_from_slice(&L3_INDEX_MAGIC.to_le_bytes());
    v.extend_from_slice(&((L3_DISK_FORMAT_VERSION as u64) << 32).to_le_bytes());
    v.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for &(tick, hash) in items {
        v.extend_from_slice(&hash.to_le_bytes());
        v.extend_from_slice(&tick.to_le_bytes());
    }
    let csum = xxh64(&v, 0);
    v.extend_from_slice(&csum.to_le_bytes());
    v
}

/// Decodes `index.bin` into `hash -> lru_tick`; any corruption yields `None`.
pub(crate) fn read_index(root: &Path) -> Option<HashMap<u64, u64>> {
    let v = fs::read(root.join("index.bin")).ok()?;
    if v.len() < 32 || (v.len() - 32) % 16 != 0 {
        return None;
    }
    let body = &v[..v.len() - 8];
    if read_u64_le(body) != L3_INDEX_MAGIC || xxh64(body, 0) != read_u64_le(&v[v.len() - 8..]) {
        return None;
    }
    let n = read_u64_le(&body[16..24]) as usize;
    if n != (body.len() - 24) / 16 {
        return None;
    }
    let mut map = HashMap::with_capacity(n);
    for i in 0..n {
        let off = 24 + i * 16;
        map.insert(read_u64_le(&body[off..]), read_u64_le(&body[off + 8..]));
    }
    Some(map)
}

/// Chain manifest file inside an entry directory (state-only checkpoints bundled with the
/// parent endpoint KV copy). Binary layout: magic u64, count u64, 7 u64 words per boundary,
/// trailing xxh64 over all preceding bytes.
pub const L3_CHAIN_MANIFEST_FILE: &str = "chain.bin";
/// Concatenated IndexPool state blobs referenced by the chain manifest.
pub const L3_CHAIN_STATES_FILE: &str = "chain_states.bin";
pub const L3_CHAIN_MAGIC: u64 = 0x4C33_4348_4149_4E01;

/// One chain boundary stored alongside a parent endpoint entry: its block hash, token count,
/// state blob location/checksum, and the checksum of the KV prefix `[0..n_blocks)` in the
/// parent `kv.r0.bin` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3ChainBoundary {
    pub hash: u64,
    pub token_count: u64,
    pub n_blocks: u64,
    pub state_offset: u64,
    pub state_len: u64,
    pub state_hash: u64,
    pub kv_prefix_hash: u64,
}

const L3_CHAIN_WORDS_PER_RECORD: usize = 7;

pub fn encode_chain_manifest(records: &[L3ChainBoundary]) -> Vec<u8> {
    let mut v = Vec::with_capacity(24 + records.len() * L3_CHAIN_WORDS_PER_RECORD * 8);
    v.extend_from_slice(&L3_CHAIN_MAGIC.to_le_bytes());
    v.extend_from_slice(&(records.len() as u64).to_le_bytes());
    for r in records {
        for w in [
            r.hash,
            r.token_count,
            r.n_blocks,
            r.state_offset,
            r.state_len,
            r.state_hash,
            r.kv_prefix_hash,
        ] {
            v.extend_from_slice(&w.to_le_bytes());
        }
    }
    let csum = xxh64(&v, 0);
    v.extend_from_slice(&csum.to_le_bytes());
    v
}

pub fn read_chain_manifest(dir: &Path) -> Result<Vec<L3ChainBoundary>> {
    let p = dir.join(L3_CHAIN_MANIFEST_FILE);
    let v = fs::read(&p).with_context(|| format!("read chain manifest {}", p.display()))?;
    decode_chain_manifest(&v).with_context(|| format!("decode chain manifest {}", p.display()))
}

pub fn decode_chain_manifest(v: &[u8]) -> Result<Vec<L3ChainBoundary>> {
    if v.len() < 24 || (v.len() - 24) % (L3_CHAIN_WORDS_PER_RECORD * 8) != 0 {
        bail!("L3 chain manifest: invalid length {}", v.len());
    }
    let body = &v[..v.len() - 8];
    if read_u64_le(body) != L3_CHAIN_MAGIC {
        bail!("L3 chain manifest: bad magic");
    }
    if xxh64(body, 0) != read_u64_le(&v[v.len() - 8..]) {
        bail!("L3 chain manifest: checksum mismatch");
    }
    let n = read_u64_le(&body[8..16]) as usize;
    if n != (body.len() - 16) / (L3_CHAIN_WORDS_PER_RECORD * 8) {
        bail!("L3 chain manifest: count {n} does not match length");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let off = 16 + i * L3_CHAIN_WORDS_PER_RECORD * 8;
        let w = |i: usize| read_u64_le(&body[off + i * 8..off + i * 8 + 8]);
        out.push(L3ChainBoundary {
            hash: w(0),
            token_count: w(1),
            n_blocks: w(2),
            state_offset: w(3),
            state_len: w(4),
            state_hash: w(5),
            kv_prefix_hash: w(6),
        });
    }
    Ok(out)
}

/// Streaming xxh64 over the first `limit` bytes of `path`.
pub fn hash_file_prefix(path: &Path, limit: u64) -> Result<(u64, u64)> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Xxh64::new(0);
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    while total < limit {
        let want = ((limit - total) as usize).min(buf.len());
        let n = f.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, h.finish()))
}
