// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-VLLM 2.3.0 — Hy4.1-flash L3 SSD prefix-cache hooks (KV blocks + IndexPool state blobs).
//
// Implemented as a second `impl ModelRunner for Hy41FlashRank` block in this child module so the
// main runner implementation (`runner.rs`) stays untouched. The engine's L3 worker copy helpers
// call these methods:
//   * `l3_kv_block_bytes` / `l3_export_kv_block` / `l3_import_kv_block`: one physical PagedKvPool
//     block = `block_size` contiguous latent-KV slots in each of the 42 layer caches. For
//     default FP16 Host-KV the external L3 page is `[layer][block_size][576]` F16 (774,144 B);
//     for `--kv-codec fp8` the authoritative L3 page is FP8 E4M3 static-scale-1.0
//     `[layer][block_size][576]` u8 (387,072 B); for `--kv-codec hq8`/`int8` it is HQ8-like A
//     `[layer][codes[block_size][576] int8][scales[block_size][2] fp16]` (42*9,280 =
//     389,760 B, no WHT). The GPU hot cache/attention stay FP16 for all three codecs.
//     The engine reports `kv_host_bytes_per_block == l3_kv_block_bytes` for every codec, so its
//     L3 save/restore path uses the Host-KV `evict/prefetch` hooks (FP8/HQ8 conversion kernels
//     on the Fast Path, generic pinned Host-page copies in overflow mode). The fallback
//     export/import below converts through the same Fast-Path converter kernels with a pinned
//     page. L3 entry fingerprints include `l3_kv_block_bytes` (+ codec string), so FP16 (774,144
//     B) and FP8 (387,072 B) legacy directories are incompatible with HQ8 (389,760 B) and are
//     skipped cleanly by the L3 store.
//   * `l3_state_bytes_for_tokens` / `l3_export_state_blob` / `l3_import_state_blob`: the IndexPool
//     prefix snapshot in a dedicated host snapshot slot, serialized as a self-describing blob:
//     `magic[8]="HY41L3S1" | version u32 | token_count u32 | n_pools u32 | tail_count u32 |
//      layer_pool_bytes u32 | layer_tail_bytes u32 | pools[12][n_pools][128] F16 |
//      tails[12][tail_count][128] F16`.
//     Pools + tails are the same bytes `prefix_state.rs` restores on `restore_gdn_states`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatStream, PinnedBuf};

use super::Hy41FlashRank;
use super::prefix_state::IndexerPrefixSnapshot;
use super::types::{
    HY41_DSA_LAYERS, HY41_INDEX_HEAD_DIM, HY41_INDEX_KPOOL, HY41_KV_LATENT, HY41_LAYERS,
};

/// External L3 KV block bytes for the Hy4.1 latent KV geometry: 42 layers x block_size x
/// per-token row bytes: FP16 (576*2 = 1,152 B), FP8 E4M3 (576 B), or HQ8-like A (576 int8
/// codes + 2 FP16 scales = 580 B, no WHT). 774,144 B / 387,072 B / 389,760 B at block16.
/// Also part of the L3 fingerprint: FP16 and FP8 legacy entries are skipped by HQ8 runs.
#[inline]
pub(super) const fn hy41_l3_kv_block_bytes(
    block_size: usize,
    kv_fp8: bool,
    kv_hq8: bool,
) -> usize {
    let row_bytes = if kv_hq8 {
        HY41_KV_LATENT + 4
    } else if kv_fp8 {
        HY41_KV_LATENT
    } else {
        HY41_KV_LATENT * 2
    };
    HY41_LAYERS * block_size * row_bytes
}

pub(super) const HY41_L3_STATE_MAGIC: &[u8; 8] = b"HY41L3S1";
pub(super) const HY41_L3_STATE_VERSION: u32 = 1;
pub(super) const HY41_L3_STATE_HEADER_BYTES: usize = 32;

/// Serialized size of the IndexPool state blob for a prefix of `token_count` tokens.
#[inline]
pub(super) fn hy41_l3_state_bytes(token_count: usize) -> usize {
    let used = (token_count / HY41_INDEX_KPOOL) + (token_count % HY41_INDEX_KPOOL);
    HY41_L3_STATE_HEADER_BYTES + HY41_DSA_LAYERS.len() * used * HY41_INDEX_HEAD_DIM * 2
}

/// Serializes a snapshot into the L3 state blob format.
pub(super) fn encode_state_blob(snap: &IndexerPrefixSnapshot) -> Vec<u8> {
    let layer_pool = snap.n_pools * HY41_INDEX_HEAD_DIM * 2;
    let layer_tail = snap.tail_count * HY41_INDEX_HEAD_DIM * 2;
    let mut v = Vec::with_capacity(
        HY41_L3_STATE_HEADER_BYTES + snap.pools.len() + snap.tails.len(),
    );
    v.extend_from_slice(HY41_L3_STATE_MAGIC);
    for w in [
        HY41_L3_STATE_VERSION,
        snap.token_count as u32,
        snap.n_pools as u32,
        snap.tail_count as u32,
        layer_pool as u32,
        layer_tail as u32,
    ] {
        v.extend_from_slice(&w.to_le_bytes());
    }
    v.extend_from_slice(&snap.pools);
    v.extend_from_slice(&snap.tails);
    v
}

/// Parses and validates a serialized state blob.
pub(super) fn decode_state_blob(bytes: &[u8]) -> Result<IndexerPrefixSnapshot> {
    if bytes.len() < HY41_L3_STATE_HEADER_BYTES || &bytes[..8] != HY41_L3_STATE_MAGIC {
        bail!("Hy4.1 L3 state blob: bad magic/short header");
    }
    let u32_at = |off: usize| -> u32 {
        let mut a = [0u8; 4];
        a.copy_from_slice(&bytes[off..off + 4]);
        u32::from_le_bytes(a)
    };
    let version = u32_at(8);
    if version != HY41_L3_STATE_VERSION {
        bail!("Hy4.1 L3 state blob: unsupported version {version}");
    }
    let token_count = u32_at(12) as usize;
    let n_pools = u32_at(16) as usize;
    let tail_count = u32_at(20) as usize;
    let layer_pool = u32_at(24) as usize;
    let layer_tail = u32_at(28) as usize;
    let layers = HY41_DSA_LAYERS.len();
    if tail_count >= HY41_INDEX_KPOOL
        || n_pools != token_count / HY41_INDEX_KPOOL
        || tail_count != token_count % HY41_INDEX_KPOOL
        || layer_pool != n_pools * HY41_INDEX_HEAD_DIM * 2
        || layer_tail != tail_count * HY41_INDEX_HEAD_DIM * 2
    {
        bail!(
            "Hy4.1 L3 state blob: inconsistent geometry token_count={token_count} n_pools={n_pools} \
             tail={tail_count}"
        );
    }
    let pools_len = layers * layer_pool;
    let tails_len = layers * layer_tail;
    if bytes.len() != HY41_L3_STATE_HEADER_BYTES + pools_len + tails_len {
        bail!(
            "Hy4.1 L3 state blob: payload len {} != {}",
            bytes.len(),
            HY41_L3_STATE_HEADER_BYTES + pools_len + tails_len
        );
    }
    let p0 = HY41_L3_STATE_HEADER_BYTES;
    Ok(IndexerPrefixSnapshot {
        token_count,
        n_pools,
        tail_count,
        pools: bytes[p0..p0 + pools_len].to_vec(),
        tails: bytes[p0 + pools_len..].to_vec(),
    })
}

impl Hy41FlashRank {
    /// Hy4.1 TP KV blocks and IndexPool prefix snapshots are replicated across ranks (verified
    /// byte-identical for TP4), so the engine dedups L3 storage to one shared KV + state copy.
    #[inline]
    pub(super) fn l3_shared_tp_replicas_impl(&self) -> bool {
        true
    }

    #[inline]
    pub(super) fn l3_kv_block_bytes_impl(&self) -> usize {
        hy41_l3_kv_block_bytes(self.bufs.block_size, self.bufs.kv_fp8, self.bufs.kv_hq8)
    }

    /// HostKV overflow fast path: authoritative KV is already in pinned Host pages, so visit
    /// each layer slice directly (no GPU sync/staging copy); returns Ok(false) outside overflow.
    pub(super) fn l3_visit_host_resident_kv_block_impl(
        &self,
        block_id: i32,
        visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool> {
        let Some(hk) = self.bufs.host_kv.as_ref() else {
            return Ok(false);
        };
        // Host-KV pages are authoritative and updated on every scatter (fast path included),
        // so background L3 export can read them without a GPU export/sync.
        if block_id < 0 {
            bail!("Hy4.1 L3 host visit: negative block {block_id}");
        }
        hk.visit_virtual_block_host_slices(block_id as usize, visit)?;
        Ok(true)
    }

    pub(super) fn l3_export_kv_block_impl(&self, block_id: i32, stream: OnecatStream) -> Result<Vec<u8>> {
        let bs = self.bufs.block_size;
        if bs == 0 || block_id < 0 {
            bail!("Hy4.1 L3 export: invalid block {block_id} (block_size={bs})");
        }
        let total_blocks = self.bufs.kv_num_slots / bs;
        if block_id as usize >= total_blocks {
            bail!(
                "Hy4.1 L3 export: block {block_id} out of range ({total_blocks} blocks)"
            );
        }
        let row_bytes = if self.bufs.kv_hq8 {
            HY41_KV_LATENT + 4
        } else if self.bufs.kv_fp8 {
            HY41_KV_LATENT
        } else {
            HY41_KV_LATENT * 2
        };
        let layer_bytes = bs * row_bytes;
        let page_bytes = HY41_LAYERS * layer_bytes;
        if self.bufs.kv_hq8 {
            // Fast Path FP16 GPU hot block -> HQ8-like A external page (fallback path only;
            // the engine's host-page hook path calls `evict_kv_block_to_host_async` instead).
            let hk = self.bufs.host_kv.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 L3 export: --kv-codec hq8|int8 requires an active Host KV tier"
                )
            })?;
            if block_id as usize >= hk.hot_capacity() {
                bail!(
                    "Hy4.1 L3 export: block {block_id} is not a hot slot (hot_capacity={})",
                    hk.hot_capacity()
                );
            }
            let mut page = PinnedBuf::<u8>::zeroed(page_bytes)?;
            let dst = HostMutPtr::from_mut_slice(page.as_mut_slice());
            super::tiered_kv::export_hot_block_to_hq8_page(
                &hk.desc(),
                block_id as usize,
                dst,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            return Ok(page.as_slice().to_vec());
        }
        if self.bufs.kv_fp8 {
            // Fast Path FP16 GPU hot block -> FP8 E4M3 external page (fallback path only;
            // the engine's host-page hook path calls `evict_kv_block_to_host_async` instead).
            let hk = self.bufs.host_kv.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 L3 export: --kv-codec fp8 requires an active Host KV tier")
            })?;
            if block_id as usize >= hk.hot_capacity() {
                bail!(
                    "Hy4.1 L3 export: block {block_id} is not a hot slot (hot_capacity={})",
                    hk.hot_capacity()
                );
            }
            let mut page = PinnedBuf::<u8>::zeroed(page_bytes)?;
            let dst = HostMutPtr::from_mut_slice(page.as_mut_slice());
            super::tiered_kv::export_hot_block_to_fp8_page(
                &hk.desc(),
                block_id as usize,
                dst,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            return Ok(page.as_slice().to_vec());
        }
        let byte_off = block_id as usize * layer_bytes;
        let mut out = vec![0u8; page_bytes];
        for layer in 0..HY41_LAYERS {
            let src = DevicePtr::from_buf_offset(&self.bufs.kv_cache[layer], byte_off);
            let dst = &mut out[layer * layer_bytes..(layer + 1) * layer_bytes];
            ops_mem::memcpy_d2h_slice_async(dst, src, stream)?;
        }
        Ok(out)
    }

    pub(super) fn l3_import_kv_block_impl(
        &mut self,
        block_id: i32,
        bytes: &[u8],
        stream: OnecatStream,
    ) -> Result<()> {
        let bs = self.bufs.block_size;
        if bs == 0 || block_id < 0 {
            bail!("Hy4.1 L3 import: invalid block {block_id} (block_size={bs})");
        }
        let total_blocks = self.bufs.kv_num_slots / bs;
        if block_id as usize >= total_blocks {
            bail!(
                "Hy4.1 L3 import: block {block_id} out of range ({total_blocks} blocks)"
            );
        }
        let row_bytes = if self.bufs.kv_hq8 {
            HY41_KV_LATENT + 4
        } else if self.bufs.kv_fp8 {
            HY41_KV_LATENT
        } else {
            HY41_KV_LATENT * 2
        };
        let layer_bytes = bs * row_bytes;
        let page_bytes = HY41_LAYERS * layer_bytes;
        if bytes.len() != page_bytes {
            bail!(
                "Hy4.1 L3 import: block {block_id} payload {} != expected {}",
                bytes.len(),
                page_bytes
            );
        }
        if self.bufs.kv_hq8 {
            // HQ8-like A page -> FP16 GPU hot block (fallback path; hook path uses prefetch).
            let hk = self.bufs.host_kv.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Hy4.1 L3 import: --kv-codec hq8|int8 requires an active Host KV tier"
                )
            })?;
            if block_id as usize >= hk.hot_capacity() {
                bail!(
                    "Hy4.1 L3 import: block {block_id} is not a hot slot (hot_capacity={})",
                    hk.hot_capacity()
                );
            }
            let mut page = PinnedBuf::<u8>::zeroed(page_bytes)?;
            page.as_mut_slice().copy_from_slice(bytes);
            let src = HostPtr::from_slice(page.as_slice());
            super::tiered_kv::import_hq8_page_to_hot_block(
                &hk.desc(),
                block_id as usize,
                src,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            return Ok(());
        }
        if self.bufs.kv_fp8 {
            // FP8 E4M3 page -> FP16 GPU hot block (fallback path; hook path uses prefetch).
            let hk = self.bufs.host_kv.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 L3 import: --kv-codec fp8 requires an active Host KV tier")
            })?;
            if block_id as usize >= hk.hot_capacity() {
                bail!(
                    "Hy4.1 L3 import: block {block_id} is not a hot slot (hot_capacity={})",
                    hk.hot_capacity()
                );
            }
            let mut page = PinnedBuf::<u8>::zeroed(page_bytes)?;
            page.as_mut_slice().copy_from_slice(bytes);
            let src = HostPtr::from_slice(page.as_slice());
            super::tiered_kv::import_fp8_page_to_hot_block(
                &hk.desc(),
                block_id as usize,
                src,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            return Ok(());
        }
        let byte_off = block_id as usize * layer_bytes;
        for layer in 0..HY41_LAYERS {
            let dst = DeviceMutPtr::from_buf_offset(&self.bufs.kv_cache[layer], byte_off);
            let src = &bytes[layer * layer_bytes..(layer + 1) * layer_bytes];
            ops_mem::memcpy_h2d_slice_async(dst, src, stream)?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn l3_state_bytes_for_tokens_impl(&self, token_count: usize) -> usize {
        if !self.indexer_enabled() {
            return 0;
        }
        hy41_l3_state_bytes(token_count)
    }

    pub(super) fn l3_export_state_blob_impl(&self, slot: i32) -> Result<Option<Vec<u8>>> {
        let Some(cache) = self.indexer_prefix.as_ref() else {
            return Ok(None);
        };
        let Some(snap) = cache.get(slot) else {
            return Ok(None);
        };
        Ok(Some(encode_state_blob(snap)))
    }

    pub(super) fn l3_import_state_blob_impl(&mut self, slot: i32, bytes: &[u8]) -> Result<()> {
        let snap = decode_state_blob(bytes)?;
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Hy4.1 L3 import: IndexPool buffers missing"))?;
        if snap.n_pools > ib.max_pools {
            bail!(
                "Hy4.1 L3 import: {} pools exceed buffer capacity {}",
                snap.n_pools,
                ib.max_pools
            );
        }
        let cache = self
            .indexer_prefix
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Hy4.1 L3 import: host prefix snapshots disabled"))?;
        cache.put(slot, snap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot(token_count: usize) -> IndexerPrefixSnapshot {
        let n_pools = token_count / HY41_INDEX_KPOOL;
        let tail_count = token_count % HY41_INDEX_KPOOL;
        IndexerPrefixSnapshot {
            token_count,
            n_pools,
            tail_count,
            pools: (0..HY41_DSA_LAYERS.len() * n_pools * HY41_INDEX_HEAD_DIM * 2)
                .map(|i| (i * 13 + 5) as u8)
                .collect(),
            tails: (0..HY41_DSA_LAYERS.len() * tail_count * HY41_INDEX_HEAD_DIM * 2)
                .map(|i| (i * 7 + 1) as u8)
                .collect(),
        }
    }

    #[test]
    fn l3_kv_block_bytes_follow_host_codec_and_skip_legacy_fp16_fingerprints() {
        // FP16: 42*16*1152 = 774,144 B; FP8 E4M3: 42*16*576 = 387,072 B; HQ8-like A:
        // 42*16*580 = 389,760 B (per-token 580 B: 576 int8 codes + 2 FP16 part scales).
        assert_eq!(hy41_l3_kv_block_bytes(16, false, false), 774_144);
        assert_eq!(hy41_l3_kv_block_bytes(16, true, false), 387_072);
        assert_eq!(hy41_l3_kv_block_bytes(16, false, true), 389_760);
        assert_eq!(
            hy41_l3_kv_block_bytes(16, false, false),
            2 * hy41_l3_kv_block_bytes(16, true, false)
        );
        // L3 dedup unique-entry sizes (100K = 6250 blocks, 512K = 32768, 1M = 65536):
        // FP8 = 2.477 / 12.684 / 25.367 GB; HQ8-like A = 2.436 / 12.772 / 25.543 GB
        // (all fit 64 GiB); FP16 would be 2x and no longer fit 1M.
        assert_eq!(6_400 * hy41_l3_kv_block_bytes(16, true, false), 2_477_260_800);
        assert_eq!(32_768 * hy41_l3_kv_block_bytes(16, true, false), 12_683_575_296);
        assert_eq!(65_536 * hy41_l3_kv_block_bytes(16, true, false), 25_367_150_592);
        assert_eq!(6_250 * hy41_l3_kv_block_bytes(16, false, true), 2_436_000_000);
        assert_eq!(32_768 * hy41_l3_kv_block_bytes(16, false, true), 12_771_655_680);
        assert_eq!(65_536 * hy41_l3_kv_block_bytes(16, false, true), 25_543_311_360);
        // Legacy FP16 (774,144 B) and FP8 (387,072 B) entries hash different block sizes;
        // HQ8 runs hash 389,760 B, so both legacy directories are skipped cleanly.
        assert_ne!(
            hy41_l3_kv_block_bytes(16, false, false),
            hy41_l3_kv_block_bytes(16, false, true)
        );
        assert_ne!(
            hy41_l3_kv_block_bytes(16, true, false),
            hy41_l3_kv_block_bytes(16, false, true)
        );
        assert_eq!(hy41_l3_kv_block_bytes(16, true, true), 389_760);
    }

    #[test]
    fn state_blob_roundtrips_and_matches_byte_formula() {
        for tokens in [1usize, 2, 3, 16, 2048, 2049, 4096] {
            let snap = sample_snapshot(tokens);
            let blob = encode_state_blob(&snap);
            assert_eq!(blob.len(), hy41_l3_state_bytes(tokens));
            let back = decode_state_blob(&blob).unwrap();
            assert_eq!(back, snap);
            assert_eq!(back.state().next_pos, tokens);
        }
    }

    #[test]
    fn state_blob_rejects_corruption_and_bad_geometry() {
        let snap = sample_snapshot(2050);
        let mut blob = encode_state_blob(&snap);
        blob[0] ^= 0xFF;
        assert!(decode_state_blob(&blob).is_err());
        let mut blob = encode_state_blob(&snap);
        blob.pop();
        assert!(decode_state_blob(&blob).is_err());
        let mut blob = encode_state_blob(&snap);
        blob[16] = 0; // n_pools no longer matches token_count
        blob[17] = 0;
        assert!(decode_state_blob(&blob).is_err());
        assert!(decode_state_blob(&[0u8; 8]).is_err());
    }
}
