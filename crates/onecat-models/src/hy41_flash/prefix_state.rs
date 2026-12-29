// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash M1.5 IndexPool prefix-state snapshots (host RAM).
//
// The engine's `HybridPrefixCache` anchors every reusable KV prefix at a block-aligned token
// boundary and pairs it with a dedicated state-snapshot slot (the `GdnSlot` state kind). For
// Hy4.1-flash the non-KV state is the compressed IndexPool:
//   * pooled keys `[12, max_pools, 128]` F16 (one row per completed 4-token group per DSA layer)
//   * incomplete-group tail `ik [12, 4, 128]` F16 (up to 3 raw normalized token keys)
//   * host bookkeeping `IndexerState { n_pools, tail_count, next_pos }`, fully determined by the
//     checkpoint's token count (`n_pools = P/4`, `tail_count = P%4`, `next_pos = P`).
//
// Snapshots are stored in host RAM keyed by the engine's dedicated prefix slot index, so the
// engine's KV capacity (`--max-context 61440` fits only ~50 spare blocks of VRAM) is untouched:
// a full 61440-token snapshot is `12 * 15362 * 128 * 2 ≈ 45 MiB`; 32 slots are allocated lazily
// at their actual prefix length (~3 MiB for 4096 tokens) and never exceed ~1.5 GiB worst case.
//
// Restore issues H2D copies of the prefix rows into `d_idx_pooled`/`d_idx_tail_ik` and sets the
// host `IndexerState` to the snapshot length, so the first step after a prefix hit starts at
// position P with the exact pool/tail state `P` tokens would have produced, then appends the
// uncached suffix normally. Save issues D2H copies of the first `n_pools` rows of the live
// state (plus the live tail rows when the checkpoint token count is the current position).
//
// Prefix checkpoint token counts are block-aligned; with `block_size % 4 == 0` (the default 16)
// they are always 4-aligned so `tail_count == 0` and the snapshot holds only pooled keys. The
// general tail path is kept for a checkpoint saved at the live position.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream};

use super::Hy41FlashRank;
use super::types::{
    HY41_DSA_LAYERS, HY41_INDEX_HEAD_DIM, HY41_INDEX_KPOOL, HY41_INDEX_TOPK, IndexerState,
};

/// Dedicated host-RAM prefix snapshot slots offered to the engine's `HybridPrefixCache`.
/// Matches the engine's own 16-slot-per-prompt endpoint bound while leaving headroom for
/// multi-turn prompt-end / decode-frontier checkpoints. Override with `HY41_PREFIX_SLOTS=N`
/// (clamped to `1..=256`) for tests or host-RAM tuning.
pub const HY41_PREFIX_SNAPSHOT_SLOTS: usize = 32;
/// Environment override for the number of host prefix snapshot slots.
pub const HY41_PREFIX_SLOTS_ENV: &str = "HY41_PREFIX_SLOTS";
const HY41_PREFIX_SLOT_MAX: usize = 256;
/// Round reusable host snapshot vector / pinned staging capacities up to 4 MiB so the
/// rolling decode-frontier saves (which grow by a few pools per checkpoint) do not
/// reallocate and copy the whole multi-MiB snapshot on every block boundary.
const PREFIX_HOST_BUF_ROUND: usize = 4 * 1024 * 1024;

fn rounded_host_bytes(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.div_ceil(PREFIX_HOST_BUF_ROUND) * PREFIX_HOST_BUF_ROUND
    }
}

/// Configured number of host prefix snapshot slots.
pub fn configured_prefix_snapshot_slots() -> usize {
    std::env::var(HY41_PREFIX_SLOTS_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(HY41_PREFIX_SNAPSHOT_SLOTS, |n| n.clamp(1, HY41_PREFIX_SLOT_MAX))
}

/// One saved IndexPool state at a block-aligned prefix length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexerPrefixSnapshot {
    /// Prefix length in tokens (`>= 1`; equals the engine's `cached_tokens` on restore).
    pub token_count: usize,
    /// Completed 4-token pools captured (`token_count / 4`).
    pub n_pools: usize,
    /// Buffered raw `ik` rows of the incomplete trailing group (`token_count % 4`).
    pub tail_count: usize,
    /// `[12][n_pools][128]` F16 pooled keys, layer-major.
    pub pools: Vec<u8>,
    /// `[12][tail_count][128]` F16 tail `ik` rows, layer-major.
    pub tails: Vec<u8>,
}

impl IndexerPrefixSnapshot {
    /// Host `IndexerState` reconstructed from the snapshot: `n_pools = P/4`, `tail = P%4`.
    #[inline]
    pub fn state(&self) -> IndexerState {
        IndexerState {
            n_pools: self.n_pools,
            tail_count: self.tail_count,
            next_pos: self.token_count,
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn total_bytes(&self) -> usize {
        self.pools.len().saturating_add(self.tails.len())
    }
}

/// F16 bytes of one DSA layer's captured pooled-key rows.
#[inline]
pub fn prefix_snapshot_layer_pool_bytes(n_pools: usize) -> usize {
    n_pools.saturating_mul(HY41_INDEX_HEAD_DIM * 2)
}

/// F16 bytes of one DSA layer's captured trailing `ik` rows.
#[inline]
pub fn prefix_snapshot_layer_tail_bytes(tail_count: usize) -> usize {
    tail_count.saturating_mul(HY41_INDEX_HEAD_DIM * 2)
}

/// Exact host snapshot bytes for a prefix of `token_count` tokens.
#[inline]
#[allow(dead_code)]
pub fn prefix_snapshot_bytes_for_token_count(token_count: usize) -> usize {
    let n_pools = token_count / HY41_INDEX_KPOOL;
    let tail_count = token_count % HY41_INDEX_KPOOL;
    HY41_DSA_LAYERS.len()
        * (prefix_snapshot_layer_pool_bytes(n_pools) + prefix_snapshot_layer_tail_bytes(tail_count))
}

/// Upper bound on one host snapshot for a resolved `max_context`.
#[inline]
pub fn prefix_snapshot_limit_bytes(max_context: usize) -> usize {
    let max_pools = max_context.div_ceil(HY41_INDEX_KPOOL) + 2;
    HY41_DSA_LAYERS.len()
        * (prefix_snapshot_layer_pool_bytes(max_pools)
            + prefix_snapshot_layer_tail_bytes(HY41_INDEX_KPOOL))
}

/// Host-side store of IndexPool prefix snapshots indexed by the engine's dedicated prefix slot
/// indices `[slot_start .. slot_start + num_slots)`.
#[derive(Debug)]
pub struct Hy41IndexerPrefixCache {
    slot_start: i32,
    slots: Vec<Option<IndexerPrefixSnapshot>>,
}

impl Hy41IndexerPrefixCache {
    pub fn new(slot_start: i32, num_slots: usize) -> Self {
        Self {
            slot_start,
            slots: vec![None; num_slots],
        }
    }

    #[inline]
    pub fn slot_start(&self) -> i32 {
        self.slot_start
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Local slot index for an absolute engine prefix slot (`None` when out of range).
    #[inline]
    pub fn slot_index(&self, slot: i32) -> Option<usize> {
        if slot < self.slot_start {
            return None;
        }
        let idx = (slot - self.slot_start) as usize;
        (idx < self.slots.len()).then_some(idx)
    }

    #[inline]
    pub fn get(&self, slot: i32) -> Option<&IndexerPrefixSnapshot> {
        self.slots.get(self.slot_index(slot)?)?.as_ref()
    }

    /// Stores `snap` in `slot`; an engine-recycled slot is simply overwritten on its next save.
    pub fn put(&mut self, slot: i32, snap: IndexerPrefixSnapshot) -> Result<()> {
        let idx = self.slot_index(slot).ok_or_else(|| {
            anyhow::anyhow!(
                "Hy4.1 prefix snapshot slot {slot} outside dedicated range [{}..{})",
                self.slot_start,
                self.slot_start + self.slots.len() as i32
            )
        })?;
        self.slots[idx] = Some(snap);
        Ok(())
    }

    /// Current host bytes held across all slots (test/diagnostic helper).
    #[allow(dead_code)]
    pub fn resident_bytes(&self) -> usize {
        self.slots
            .iter()
            .filter_map(Option::as_ref)
            .map(IndexerPrefixSnapshot::total_bytes)
            .sum()
    }
}

impl Hy41FlashRank {
    /// Saves the IndexPool state as of `token_count` into engine prefix slot `dst_slot`.
    ///
    /// Rolling decode-frontier saves update the same slot by a few pools every block
    /// boundary. When the slot already holds a tail-free snapshot at an earlier token count
    /// whose last pooled rows match the live device state (the state is purely appended, so
    /// matching the trailing pools proves the same state lineage), only the newly appended
    /// pools are copied D2H and the existing host rows are shifted to the new layer stride.
    /// Otherwise the full state is copied (reusing the slot's host vector capacity). The
    /// synchronous pageable copies guarantee the host snapshot is complete on return for L3
    /// export / restore.
    pub(super) fn prefix_snapshot_save(
        &mut self,
        dst_slot: i32,
        bank: usize,
        token_count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let slot_idx = self
            .indexer_prefix
            .as_ref()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 prefix snapshot save requested while host snapshots are disabled"
                )
            })?
            .slot_index(dst_slot)
            .ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 prefix snapshot slot {dst_slot} outside dedicated range")
            })?;
        let state = *self.indexer_banks.get(bank).ok_or_else(|| {
            anyhow::anyhow!("Hy4.1 prefix snapshot save: IndexPool bank {bank} out of range")
        })?;
        let layers = HY41_DSA_LAYERS.len();
        let hd = HY41_INDEX_HEAD_DIM;
        let (_max_pools, layer_pool, layer_tail, pools_len, tails_len) = {
            let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 IndexPool buffers missing during prefix save")
            })?;
            if token_count == 0 || token_count > state.next_pos {
                bail!(
                    "Hy4.1 IndexPool snapshot: token_count {token_count} outside live position {}",
                    state.next_pos
                );
            }
            let n_pools = token_count / HY41_INDEX_KPOOL;
            let tail_count = token_count % HY41_INDEX_KPOOL;
            if n_pools > state.n_pools {
                bail!(
                    "Hy4.1 IndexPool snapshot: token_count {token_count} needs {n_pools} pools but the \
                     live state has only {}",
                    state.n_pools
                );
            }
            if tail_count > 0 && token_count != state.next_pos {
                bail!(
                    "Hy4.1 IndexPool snapshot: token_count {token_count} is not 4-aligned and is not \
                     the live position {}; its trailing ik rows were already consumed into a pool \
                     (use a block size that is a multiple of 4)",
                    state.next_pos
                );
            }
            if n_pools > ib.max_pools {
                bail!(
                    "Hy4.1 IndexPool snapshot: {n_pools} pools exceed buffer capacity {}",
                    ib.max_pools
                );
            }
            let layer_pool = prefix_snapshot_layer_pool_bytes(n_pools);
            let layer_tail = prefix_snapshot_layer_tail_bytes(tail_count);
            (
                ib.max_pools,
                layer_pool,
                layer_tail,
                layers * layer_pool,
                layers * layer_tail,
            )
        };
        let n_pools = token_count / HY41_INDEX_KPOOL;
        let tail_count = token_count % HY41_INDEX_KPOOL;
        // Try the append-only rolling update when this slot already holds a tail-free
        // snapshot. Validate the trailing 4 pooled rows of every DSA layer against the live
        // device state before trusting the slot's prefix lineage.
        let mut incremental = false;
        let mut shift_from: Option<(usize, usize)> = None;
        if tail_count == 0 && n_pools > 0 {
            let old_meta = self.indexer_prefix.as_ref().and_then(|cache| {
                cache.slots[slot_idx].as_ref().and_then(|snap| {
                    (snap.tail_count == 0 && snap.n_pools > 0 && snap.n_pools <= n_pools)
                        .then_some((snap.token_count, snap.n_pools))
                })
            });
            if let Some((old_token_count, old_n_pools)) = old_meta {
                if token_count >= old_token_count {
                    let k = old_n_pools.min(4);
                    let row_bytes = hd * 2;
                    let mut sample = vec![0u8; layers * k * row_bytes];
                    let mut ok = true;
                    {
                        let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("Hy4.1 IndexPool buffers missing during prefix save")
                        })?;
                        for layer in 0..layers {
                            let src = DevicePtr::from_buf_offset(
                                &ib.d_idx_pooled,
                                ib.pooled_layer_offset_bytes(bank, layer)
                                    + (old_n_pools - k) * row_bytes,
                            );
                            let dst = &mut sample
                                [layer * k * row_bytes..(layer + 1) * k * row_bytes];
                            ops_mem::memcpy_d2h_slice_async(dst, src, stream)?;
                        }
                    }
                    let cache = self.indexer_prefix.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("Hy4.1 prefix cache missing during save")
                    })?;
                    if let Some(snap) = cache.slots[slot_idx].as_ref() {
                        let old_layer_pool = prefix_snapshot_layer_pool_bytes(old_n_pools);
                        if snap.pools.len() != layers * old_layer_pool {
                            ok = false;
                        } else {
                            for layer in 0..layers {
                                let old_off =
                                    layer * old_layer_pool + (old_n_pools - k) * row_bytes;
                                let smp_off = layer * k * row_bytes;
                                if snap.pools[old_off..old_off + k * row_bytes]
                                    != sample[smp_off..smp_off + k * row_bytes]
                                {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    } else {
                        ok = false;
                    }
                    if ok {
                        incremental = true;
                        shift_from = Some((old_n_pools, old_token_count));
                    }
                }
            }
        }
        let cache = self
            .indexer_prefix
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Hy4.1 prefix cache missing during save"))?;
        let old_snap = cache.slots[slot_idx].take();
        let (mut pools, mut tails) = match old_snap {
            Some(old) => (old.pools, old.tails),
            None => (Vec::new(), Vec::new()),
        };
        if incremental {
            let (old_n_pools, _) = shift_from.ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 incremental snapshot missing previous pool count")
            })?;
            let row_bytes = hd * 2;
            let old_layer_pool = prefix_snapshot_layer_pool_bytes(old_n_pools);
            if pools.capacity() < pools_len {
                pools.reserve(pools_len - pools.len());
            }
            if pools.len() < pools_len {
                pools.resize(pools_len, 0);
            } else {
                pools.truncate(pools_len);
            }
            // Move each layer's existing rows from the old stride to the new stride
            // (back to front so the overlapping ranges are safe).
            for layer in (1..layers).rev() {
                let old_off = layer * old_layer_pool;
                let new_off = layer * layer_pool;
                pools.copy_within(old_off..old_off + old_layer_pool, new_off);
            }
            let pool_dst = &mut pools;
            let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 IndexPool buffers missing during prefix save")
            })?;
            let new_pools = n_pools - old_n_pools;
            if new_pools > 0 {
                for layer in 0..layers {
                    let src = DevicePtr::from_buf_offset(
                        &ib.d_idx_pooled,
                        ib.pooled_layer_offset_bytes(bank, layer) + old_n_pools * row_bytes,
                    );
                    let off = layer * layer_pool + old_n_pools * row_bytes;
                    let dst = &mut pool_dst[off..off + new_pools * row_bytes];
                    ops_mem::memcpy_d2h_slice_async(dst, src, stream)?;
                }
            }
            tails.clear();
        } else {
            if pools.capacity() < pools_len {
                pools = Vec::with_capacity(rounded_host_bytes(pools_len));
            }
            if pools.len() < pools_len {
                pools.resize(pools_len, 0);
            } else {
                pools.truncate(pools_len);
            }
            if tails.capacity() < tails_len {
                tails = Vec::with_capacity(rounded_host_bytes(tails_len));
            }
            if tails.len() < tails_len {
                tails.resize(tails_len, 0);
            } else {
                tails.truncate(tails_len);
            }
            {
                let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Hy4.1 IndexPool buffers missing during prefix save")
                })?;
                if layer_pool > 0 {
                    for layer in 0..layers {
                        let src = DevicePtr::from_buf_offset(
                            &ib.d_idx_pooled,
                            ib.pooled_layer_offset_bytes(bank, layer),
                        );
                        let dst = &mut pools[layer * layer_pool..(layer + 1) * layer_pool];
                        ops_mem::memcpy_d2h_slice_async(dst, src, stream)?;
                    }
                }
                if layer_tail > 0 {
                    for layer in 0..layers {
                        let src = DevicePtr::from_buf_offset(
                            &ib.d_idx_tail_ik,
                            ib.tail_layer_offset_bytes(bank, layer),
                        );
                        let dst = &mut tails[layer * layer_tail..(layer + 1) * layer_tail];
                        ops_mem::memcpy_d2h_slice_async(dst, src, stream)?;
                    }
                }
            }
        }
        let cache = self
            .indexer_prefix
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Hy4.1 prefix cache missing during save"))?;
        cache.slots[slot_idx] = Some(IndexerPrefixSnapshot {
            token_count,
            n_pools,
            tail_count,
            pools,
            tails,
        });
        Ok(())
    }

    /// Restores the IndexPool state of prefix slot `src_slot` into the live device buffers and
    /// host state, and clears the active slot's Engram history so the next step seeds its 3-gram
    /// hash from `StepInput.engram_prefix_seeds` (the three tokens before the prefix end).
    pub(super) fn prefix_snapshot_restore(
        &mut self,
        src_slot: i32,
        dst_active_slot: i32,
        live_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        // A freshly admitted sequence may land on a recycled slot that still carries a stale
        // mapping; clear it before allocating a bank for the restored snapshot.
        let bank = self.allocate_indexer_bank_for_restore(dst_active_slot, live_slots)?;
        let restored = {
            let cache = self.indexer_prefix.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 prefix snapshot restore (slot {src_slot}) requested while host \
                     snapshots are disabled"
                )
            })?;
            let snap = cache.get(src_slot).ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 prefix snapshot restore: dedicated slot {src_slot} has no saved IndexPool \
                     state; prefix cache state and its KV blocks are out of sync"
                )
            })?;
            let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 IndexPool buffers missing during prefix restore")
            })?;
            if snap.n_pools > ib.max_pools {
                bail!(
                    "Hy4.1 prefix snapshot restore: {} pools exceed buffer capacity {}",
                    snap.n_pools,
                    ib.max_pools
                );
            }
            let layers = HY41_DSA_LAYERS.len();
            let layer_pool = prefix_snapshot_layer_pool_bytes(snap.n_pools);
            let layer_tail = prefix_snapshot_layer_tail_bytes(snap.tail_count);
            if snap.pools.len() != layers * layer_pool || snap.tails.len() != layers * layer_tail {
                bail!(
                    "Hy4.1 prefix snapshot restore: corrupt snapshot layout for token_count {}",
                    snap.token_count
                );
            }
            for layer in 0..layers {
                if layer_pool > 0 {
                    let dst = DeviceMutPtr::from_buf_offset(
                        &ib.d_idx_pooled,
                        ib.pooled_layer_offset_bytes(bank, layer),
                    );
                    ops_mem::memcpy_h2d_slice_async(
                        dst,
                        &snap.pools[layer * layer_pool..(layer + 1) * layer_pool],
                        stream,
                    )?;
                }
                if layer_tail > 0 {
                    let dst = DeviceMutPtr::from_buf_offset(
                        &ib.d_idx_tail_ik,
                        ib.tail_layer_offset_bytes(bank, layer),
                    );
                    ops_mem::memcpy_h2d_slice_async(
                        dst,
                        &snap.tails[layer * layer_tail..(layer + 1) * layer_tail],
                        stream,
                    )?;
                }
            }
            snap.state()
        };
        if let Some(state) = self.indexer_banks.get_mut(bank) {
            *state = restored;
        }
        self.mark_indexer_slot_fresh(dst_active_slot);
        if dst_active_slot >= 0 && (dst_active_slot as usize) < self.engram_hist.len() {
            self.engram_hist[dst_active_slot as usize] = [-1; 3];
        }
        Ok(())
    }
}

/// `HY41_INDEX_TOPK` is part of the same reference geometry; keep the import checked against
/// the selection bound the snapshot state must cover.
const _: () = assert!(HY41_INDEX_TOPK == 2048);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_layout_matches_reference_geometry() {
        assert_eq!(HY41_DSA_LAYERS.len(), 12);
        assert_eq!(prefix_snapshot_bytes_for_token_count(2048), 12 * 512 * 128 * 2);
        assert_eq!(
            prefix_snapshot_bytes_for_token_count(4096),
            12 * 1024 * 128 * 2
        );
        // Non-4-aligned prefix: pooled rows plus raw tail rows.
        assert_eq!(
            prefix_snapshot_bytes_for_token_count(4099),
            12 * (1024 + 3) * 128 * 2
        );
        // A 61,440-token snapshot stays ~45 MiB.
        let full = prefix_snapshot_bytes_for_token_count(61_440);
        assert_eq!(full, 12 * 15_360 * 128 * 2);
        assert!(full < 64 * 1024 * 1024);
        // Upper bound covers max_pools = ceil(max_context/4)+2 plus a full tail group.
        assert!(prefix_snapshot_limit_bytes(61_440) > full);
        assert!(prefix_snapshot_limit_bytes(2049) >= prefix_snapshot_bytes_for_token_count(2049));
    }

    #[test]
    fn snapshot_state_is_derived_from_token_count() {
        let snap = IndexerPrefixSnapshot {
            token_count: 2050,
            n_pools: 512,
            tail_count: 2,
            pools: Vec::new(),
            tails: Vec::new(),
        };
        assert_eq!(
            snap.state(),
            IndexerState {
                n_pools: 512,
                tail_count: 2,
                next_pos: 2050
            }
        );
        let aligned = IndexerPrefixSnapshot {
            token_count: 4080,
            n_pools: 1020,
            tail_count: 0,
            pools: Vec::new(),
            tails: Vec::new(),
        };
        assert_eq!(
            aligned.state(),
            IndexerState {
                n_pools: 1020,
                tail_count: 0,
                next_pos: 4080
            }
        );
    }

    #[test]
    fn slot_cache_maps_engine_prefix_slots_and_overwrites_recycled_slots() {
        let mut cache = Hy41IndexerPrefixCache::new(2, 4);
        assert_eq!(cache.slot_start(), 2);
        assert_eq!(cache.num_slots(), 4);
        assert_eq!(cache.slot_index(2), Some(0));
        assert_eq!(cache.slot_index(5), Some(3));
        assert_eq!(cache.slot_index(1), None);
        assert_eq!(cache.slot_index(6), None);
        assert!(cache.get(2).is_none());

        let snap = |token_count: usize| IndexerPrefixSnapshot {
            token_count,
            n_pools: token_count / 4,
            tail_count: token_count % 4,
            pools: vec![
                token_count as u8;
                HY41_DSA_LAYERS.len() * prefix_snapshot_layer_pool_bytes(token_count / 4)
            ],
            tails: vec![
                0u8;
                HY41_DSA_LAYERS.len() * prefix_snapshot_layer_tail_bytes(token_count % 4)
            ],
        };
        cache.put(2, snap(2048)).unwrap();
        cache.put(5, snap(16)).unwrap();
        assert_eq!(cache.get(2).unwrap().token_count, 2048);
        assert_eq!(cache.get(5).unwrap().token_count, 16);
        assert_eq!(
            cache.resident_bytes(),
            prefix_snapshot_bytes_for_token_count(2048)
                + prefix_snapshot_bytes_for_token_count(16)
        );
        // An engine-recycled slot is overwritten by the next save.
        cache.put(2, snap(4096)).unwrap();
        assert_eq!(cache.get(2).unwrap().token_count, 4096);
        assert!(cache.put(1, snap(16)).is_err());
        assert!(cache.put(6, snap(16)).is_err());
    }

    #[test]
    fn default_slot_budget_is_bounded_host_ram() {
        assert!(HY41_PREFIX_SNAPSHOT_SLOTS >= 16);
        // Worst-case (all slots full 61,440-token snapshots) stays well under 2 GiB.
        let worst =
            HY41_PREFIX_SNAPSHOT_SLOTS * prefix_snapshot_limit_bytes(61_440);
        assert!(worst < 2 * 1024 * 1024 * 1024, "worst-case {worst} bytes");
    }
}
