// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash Active Host KV tier (100K context, small GPU hot pool).
//
// Geometry: 42 latent KV layers x 576 elements/token x block_size=16. The GPU hot cache
// and attention math always use FP16 latent rows (`[layer][hot_block][block_size][576]`
// FP16, 756 KiB/block). Authoritative Host pages are FP16 (756 KiB/block, `kv_fp8=false,
// kv_hq8=false`), FP8 E4M3 static-scale-1.0 with no scales (378 KiB/block, `kv_fp8=true`;
// row 576 B, layer slice 9,216 B, page 387,072 B), or HQ8-like A (per-token cmpr512+kpe64
// int8 codes + 2 FP16 part scales, no WHT; 580 B/row, 9,280 B layer slice, 389,760 B page,
// `kv_hq8=true`). Host pages live in pinned, UVA-mapped Host RAM
// (`[layer][virtual_block][block_size][576]`); the GPU keeps a small direct-mapped FP16
// hot cache (`hot_capacity` blocks/layer, sized from actual free VRAM with a headroom reserve) and the
// existing per-layer gather/expand working buffers for the current batch. Fast Path
// (`blocks < hot_capacity`, overflow inactive) is untouched: identity-mapped GPU FP16 KV,
// original kernels, zero host traffic. On the first overflow transition all identity hot
// blocks are copied/converted to their Host pages once; afterwards writes go to Host pages
// (+ hot-tail mirror; hot mirror holds exact FP16 on the FP16 path, or deterministic
// dequantized values for FP8/HQ8) and reads resolve hot FP16 or Host (dequantized) rows.
//
// Prefix/L2/L3: external prefix page layout is `[layer][block_size][576]` = 756 KiB FP16
// or 378 KiB FP8 E4M3; in overflow mode a prefix slot is a zero-PCIe CPU copy of the Host
// pages (and back); in Fast Path it is 42 layer-slice DMA copies (FP16) or the FP16 hot
// block <-> FP8 page converter kernels (FP8). IndexPool prefix snapshots remain in
// `prefix_state.rs` host RAM.
//
// TP dedup: latent KV is bit-identical across all TP ranks, so every rank in a replica
// group (`kv_replica_group_size`, TP4 at DCP1) references the SAME process-wide 42-layer
// pinned Host slab through an `Arc<SharedHostSlab>` registry keyed by geometry+group.
// The first rank to arrive allocates the slab; peer ranks reuse it even concurrently.
// GPU hot cache, hot tags and overflow state stay per-rank.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context, Result, bail};
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::hy41_host_kv as ops_host_kv;
use onecat_ops::mem as ops_mem;
use onecat_ops::hy41_indexer::kv_gather_sparse_fp16;
use onecat_ops::mla::{kv_gather_fp16, kv_scatter_fp16};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatHy41HostKvDesc,
    OnecatHy41KvGatherDesc, OnecatHy41KvGatherSparseDesc, OnecatHy41KvScatterDesc,
    OnecatStream, PinnedBuf, Session,
};
use tracing::info;

use super::Hy41FlashRank;

use super::types::{HY41_KV_LATENT, HY41_LAYERS};

/// Tokens per KV block (fixed by the Hy4.1 runner / scheduler contract).
pub const HY41_HOST_BLOCK_SIZE: usize = 16;
/// FP16 bytes of one latent row (576 elements).
pub const HY41_LATENT_ROW_BYTES: usize = HY41_KV_LATENT * 2;
/// FP8 E4M3 bytes of one latent row (576 elements, static scale 1.0, no scales).
pub const HY41_LATENT_ROW_BYTES_FP8: usize = HY41_KV_LATENT;
/// FP16 bytes of one layer's block payload (`block_size * 576 * 2 = 18,432`).
pub const HY41_LAYER_BLOCK_BYTES: usize = HY41_HOST_BLOCK_SIZE * HY41_LATENT_ROW_BYTES;
/// FP8 E4M3 bytes of one layer's block payload (`block_size * 576 = 9,216`).
pub const HY41_LAYER_BLOCK_BYTES_FP8: usize = HY41_HOST_BLOCK_SIZE * HY41_LATENT_ROW_BYTES_FP8;
/// Contiguous external prefix / L2 / L3 page for one virtual block across all 42 layers:
/// `[layer][block_size][576]` FP16 = 774,144 B (756 KiB).
pub const HY41_HOST_PAGE_BYTES: usize = HY41_LAYERS * HY41_LAYER_BLOCK_BYTES;
/// Contiguous external FP8 E4M3 page for one virtual block across all 42 layers:
/// `[layer][block_size][576]` = 387,072 B (378 KiB); GPU hot blocks remain FP16.
pub const HY41_HOST_PAGE_BYTES_FP8: usize = HY41_LAYERS * HY41_LAYER_BLOCK_BYTES_FP8;
/// HQ8-like A bytes of one token row: 576 int8 codes (cmpr512 + kpe64) + 2 FP16 part
/// scales (4 B) = 580 B. Layer block = `[codes[block_size][576] int8][scales[block_size][2]
/// fp16]` (9,280 B at block16); page = 42 * 9,280 = 389,760 B.
pub const HY41_LATENT_ROW_BYTES_HQ8: usize = HY41_KV_LATENT + 4;
/// HQ8-like A bytes of one layer's block payload (`16 * 580 = 9,280`).
pub const HY41_LAYER_BLOCK_BYTES_HQ8: usize = HY41_HOST_BLOCK_SIZE * HY41_LATENT_ROW_BYTES_HQ8;
/// Contiguous external HQ8-like A page for one virtual block across all 42 layers:
/// `[layer][codes][scales]` = 389,760 B; GPU hot blocks remain FP16.
pub const HY41_HOST_PAGE_BYTES_HQ8: usize = HY41_LAYERS * HY41_LAYER_BLOCK_BYTES_HQ8;

/// Bytes of one token row in the authoritative Host/L3 page format: FP16 (1,152 B), FP8
/// E4M3 (576 B), or HQ8-like A (580 B). `kv_fp8` and `kv_hq8` are mutually exclusive.
#[inline]
pub const fn hy41_host_row_bytes(kv_fp8: bool, kv_hq8: bool) -> usize {
    if kv_hq8 {
        HY41_LATENT_ROW_BYTES_HQ8
    } else if kv_fp8 {
        HY41_LATENT_ROW_BYTES_FP8
    } else {
        HY41_LATENT_ROW_BYTES
    }
}

/// Contiguous prefix/L3/overflow page bytes for one virtual block across all 42 layers.
#[inline]
pub const fn hy41_host_page_bytes(block_size: usize, kv_fp8: bool, kv_hq8: bool) -> usize {
    if block_size == HY41_HOST_BLOCK_SIZE {
        if kv_hq8 {
            HY41_HOST_PAGE_BYTES_HQ8
        } else if kv_fp8 {
            HY41_HOST_PAGE_BYTES_FP8
        } else {
            HY41_HOST_PAGE_BYTES
        }
    } else {
        HY41_LAYERS * block_size * hy41_host_row_bytes(kv_fp8, kv_hq8)
    }
}

struct NumaInterleaveGuard(bool);

impl NumaInterleaveGuard {
    fn enter() -> Self {
        Self(set_thread_numa_interleave())
    }
}

impl Drop for NumaInterleaveGuard {
    fn drop(&mut self) {
        if self.0 {
            reset_thread_numa_policy();
        }
    }
}

/// Process-wide shared pinned 42-layer Host slab for one KV replica group.
struct SharedHostSlab {
    /// Bytes per layer: `total_virtual_blocks * block_size * (576 or 576*2)`.
    layer_bytes: usize,
    host_layers: Vec<PinnedBuf<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SharedSlabKey {
    total_virtual_blocks: usize,
    block_size: usize,
    group_id: usize,
    /// FP16 / FP8 E4M3 / HQ8-like A authoritative Host pages are different slab layouts
    /// and never alias.
    kv_fp8: bool,
    kv_hq8: bool,
}

/// Attributes of one shared slab lookup (geometry + replica group).
#[derive(Debug, Clone, Copy)]
struct SharedSlabSpec {
    key: SharedSlabKey,
    layer_bytes: usize,
}

/// Deterministic shared-slab key for rank `rank` with `replica_group_size` ranks sharing
/// one identical latent KV copy: ranks `[g*group, (g+1)*group)` share group `g`. With
/// `replica_group_size == 1` every rank gets its own private slab (`group_id = rank`).
fn shared_slab_spec(
    total_virtual_blocks: usize,
    block_size: usize,
    rank: usize,
    replica_group_size: usize,
    kv_fp8: bool,
    kv_hq8: bool,
) -> Result<SharedSlabSpec> {
    if kv_fp8 && kv_hq8 {
        bail!("Hy41HostKv: kv_fp8 and kv_hq8 are mutually exclusive");
    }
    if block_size != HY41_HOST_BLOCK_SIZE {
        bail!(
            "Hy41HostKv: unsupported block_size {block_size} (expected {HY41_HOST_BLOCK_SIZE})"
        );
    }
    if total_virtual_blocks == 0 {
        bail!("Hy41HostKv: zero host pages");
    }
    let group = replica_group_size.max(1);
    let layer_bytes = total_virtual_blocks
        .checked_mul(block_size)
        .and_then(|v| v.checked_mul(hy41_host_row_bytes(kv_fp8, kv_hq8)))
        .context("Hy41HostKv host layer byte size overflow")?;
    Ok(SharedSlabSpec {
        key: SharedSlabKey {
            total_virtual_blocks,
            block_size,
            group_id: rank / group,
            kv_fp8,
            kv_hq8,
        },
        layer_bytes,
    })
}

fn shared_host_slab_registry() -> &'static Mutex<HashMap<SharedSlabKey, Weak<SharedHostSlab>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<SharedSlabKey, Weak<SharedHostSlab>>>> =
        OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns `(slab, reused)` for `spec`. The registry mutex is held across the 42-layer
/// pinned allocation so concurrent rank workers wait for the first allocation instead of
/// duplicating the slab; dead `Weak` entries are pruned on every lookup.
fn acquire_shared_host_slab(
    device_id: i32,
    spec: SharedSlabSpec,
) -> Result<(Arc<SharedHostSlab>, bool)> {
    let mut registry = shared_host_slab_registry()
        .lock()
        .map_err(|_| anyhow::anyhow!("Hy41 shared Host-KV slab registry poisoned"))?;
    registry.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = registry.get(&spec.key).and_then(Weak::upgrade) {
        return Ok((existing, true));
    }
    let mut host_layers = Vec::with_capacity(HY41_LAYERS);
    {
        let _numa = NumaInterleaveGuard::enter();
        let total_gib = (HY41_LAYERS * spec.layer_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
        for li in 0..HY41_LAYERS {
            let slab = PinnedBuf::prefaulted(device_id, spec.layer_bytes);
            host_layers.push(slab.with_context(|| {
                format!(
                    "failed to pin {:.2} GiB Host RAM for Hy4.1 shared Active Host KV \
                     (layer={li}/{HY41_LAYERS}, total={total_gib:.2} GiB); check host RAM / \
                     `ulimit -l` or pass a smaller `--hicache-gb`",
                    spec.layer_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                )
            })?);
        }
    }
    let slab = Arc::new(SharedHostSlab {
        layer_bytes: spec.layer_bytes,
        host_layers,
    });
    registry.insert(spec.key, Arc::downgrade(&slab));
    Ok((slab, false))
}

/// Pinned Host KV slabs + GPU hot-cache tag directory for the Hy4.1 Active Host KV tier.
pub struct Hy41HostKv {
    total_virtual_blocks: usize,
    hot_capacity: usize,
    block_size: usize,
    /// Authoritative Host/L3 pages are FP8 E4M3 (378 KiB/block); GPU hot pool stays FP16.
    kv_fp8: bool,
    /// Authoritative Host/L3 pages are HQ8-like A (389,760 B/block); GPU hot pool stays FP16.
    kv_hq8: bool,
    /// Shared per-replica-group pinned UVA Host slabs `[42][total_virtual_blocks][16][576]`.
    host_slab: Arc<SharedHostSlab>,
    layer_host_ptrs: DeviceBuffer,
    layer_hot_ptrs: DeviceBuffer,
    hot_tags: DeviceBuffer,
    overflow_active: AtomicBool,
}

impl Hy41HostKv {
    /// Allocates pinned Host slabs (NUMA-interleaved) and the GPU directory for an
    /// active host tier with `total_virtual_blocks` virtual blocks and `hot_capacity`
    /// GPU hot blocks per layer. `hot_layers` are the already-allocated GPU layer
    /// slices `[hot_capacity + 1][block_size][576]` (slot `hot_capacity` is dummy).
    pub fn alloc(
        sess: &Session,
        total_virtual_blocks: usize,
        hot_capacity: usize,
        hot_layers: &[DeviceBuffer],
        replica_group_size: usize,
        rank: usize,
        kv_fp8: bool,
        kv_hq8: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        if kv_fp8 && kv_hq8 {
            bail!("Hy41HostKv::alloc: kv_fp8 and kv_hq8 are mutually exclusive");
        }
        if hot_layers.len() != HY41_LAYERS {
            bail!(
                "Hy41HostKv::alloc: expected {HY41_LAYERS} hot KV layers, got {}",
                hot_layers.len()
            );
        }
        if hot_capacity == 0 || total_virtual_blocks <= hot_capacity {
            bail!(
                "Hy41HostKv::alloc: invalid geometry hot={hot_capacity} total={total_virtual_blocks}"
            );
        }
        if hot_capacity > total_virtual_blocks {
            bail!("Hy41HostKv::alloc: hot_capacity {hot_capacity} > host pages {total_virtual_blocks}");
        }
        let group = replica_group_size.max(1);
        let spec = shared_slab_spec(
            total_virtual_blocks,
            HY41_HOST_BLOCK_SIZE,
            rank,
            group,
            kv_fp8,
            kv_hq8,
        )?;
        let (host_slab, slab_reused) = acquire_shared_host_slab(sess.device_id(), spec)?;
        let shared_gib =
            (HY41_LAYERS * host_slab.layer_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
        info!(
            rank,
            replica_group_size = group,
            host_slab_group = spec.key.group_id,
            host_pages = total_virtual_blocks,
            kv_fp8,
            kv_hq8,
            host_page_bytes = hy41_host_page_bytes(HY41_HOST_BLOCK_SIZE, kv_fp8, kv_hq8),
            host_slab_gib = format_args!("{:.2}", shared_gib),
            slab_reused,
            "Hy41 shared pinned Host-KV slab"
        );
        let host_addrs: Vec<u64> = host_slab
            .host_layers
            .iter()
            .map(|b| b.as_device_mut_ptr().as_u64())
            .collect();
        let hot_addrs: Vec<u64> = hot_layers
            .iter()
            .map(|b| DevicePtr::from_buf(b).as_u64())
            .collect();
        let layer_host_ptrs = sess.alloc_buffer(HY41_LAYERS * 8)?;
        layer_host_ptrs.copy_from_host_slice(&host_addrs, stream)?;
        let layer_hot_ptrs = sess.alloc_buffer(HY41_LAYERS * 8)?;
        layer_hot_ptrs.copy_from_host_slice(&hot_addrs, stream)?;
        let hot_tags = sess.alloc_zeroed(HY41_LAYERS * hot_capacity * 8, stream)?;
        Ok(Self {
            total_virtual_blocks,
            hot_capacity,
            block_size: HY41_HOST_BLOCK_SIZE,
            kv_fp8,
            kv_hq8,
            host_slab,
            layer_host_ptrs,
            layer_hot_ptrs,
            hot_tags,
            overflow_active: AtomicBool::new(false),
        })
    }

    #[inline]
    pub fn total_virtual_blocks(&self) -> usize {
        self.total_virtual_blocks
    }

    #[inline]
    pub fn hot_capacity(&self) -> usize {
        self.hot_capacity
    }

    /// Whether authoritative Host/L3 pages are FP8 E4M3 (GPU hot pool stays FP16).
    #[inline]
    pub fn is_fp8(&self) -> bool {
        self.kv_fp8
    }

    /// Whether authoritative Host/L3 pages are HQ8-like A (int8 codes + 2 FP16 scales).
    #[inline]
    pub fn is_hq8(&self) -> bool {
        self.kv_hq8
    }

    /// Total pinned bytes of this shared 42-layer Host slab (unique per replica group).
    #[inline]
    pub fn host_slab_bytes(&self) -> usize {
        HY41_LAYERS * self.host_slab.layer_bytes
    }

    /// Contiguous external prefix/L2/L3 page bytes for one virtual block (756 KiB FP16 /
    /// 378 KiB FP8 E4M3 / 389,760 B HQ8-like A).
    #[inline]
    pub fn host_page_bytes(&self) -> usize {
        hy41_host_page_bytes(self.block_size, self.kv_fp8, self.kv_hq8)
    }

    #[inline]
    pub fn is_overflow_active(&self) -> bool {
        self.overflow_active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn desc(&self) -> OnecatHy41HostKvDesc {
        OnecatHy41HostKvDesc {
            layer_host_ptrs: self.layer_host_ptrs.as_ptr() as *const u64,
            layer_hot_ptrs: self.layer_hot_ptrs.as_ptr() as *const u64,
            hot_tags: self.hot_tags.as_mut_ptr() as *mut u64,
            num_layers: HY41_LAYERS as i32,
            host_pages: self.total_virtual_blocks as i32,
            hot_capacity: self.hot_capacity as i32,
            block_size: self.block_size as i32,
            latent_dim: HY41_KV_LATENT as i32,
            kv_fp8: i32::from(self.kv_fp8),
            kv_hq8: i32::from(self.kv_hq8),
        }
    }

    /// Toggles overflow mode; on the first transition into overflow seeds every
    /// identity-mapped hot block into its Host page; on drain clears hot tags so the
    /// Fast Path identity mapping is clean again.
    pub fn set_overflow(&self, active: bool, stream: OnecatStream) -> Result<()> {
        let prev = self.overflow_active.load(Ordering::Acquire);
        if prev == active {
            return Ok(());
        }
        if active {
            ops_host_kv::seed(&self.desc(), stream)?;
        } else {
            ops_host_kv::clear_hot(&self.desc(), stream)?;
        }
        self.overflow_active.store(active, Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn scatter(
        &self,
        layer: usize,
        src: DevicePtr,
        slot_mapping: DevicePtr,
        num_tokens: i32,
        allow_hot: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_host_kv::scatter(
            &self.desc(),
            layer as i32,
            src.as_ptr(),
            slot_mapping.as_typed_ptr::<i32>(),
            num_tokens,
            allow_hot,
            stream,
        )
    }

    #[inline]
    pub fn gather(
        &self,
        layer: usize,
        block_table: DevicePtr,
        out: DeviceMutPtr,
        seq_len: i32,
        start_pos: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_host_kv::gather(
            &self.desc(),
            layer as i32,
            block_table.as_typed_ptr::<i32>(),
            out.as_mut_ptr(),
            seq_len,
            start_pos,
            stream,
        )
    }

    #[inline]
    pub fn gather_sparse(
        &self,
        layer: usize,
        block_table: DevicePtr,
        positions: DevicePtr,
        out: DeviceMutPtr,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_host_kv::gather_sparse(
            &self.desc(),
            layer as i32,
            block_table.as_typed_ptr::<i32>(),
            positions.as_typed_ptr::<i32>(),
            out.as_mut_ptr(),
            count,
            stream,
        )
    }

    /// Copies one virtual block's 42 layer slices from authoritative Host pages into a
    /// contiguous external prefix page `[layer][block_size][576]` (zero PCIe).
    pub fn copy_virtual_block_host_to_prefix(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        block_size: usize,
    ) -> Result<usize> {
        let layer_bytes = block_size * hy41_host_row_bytes(self.kv_fp8, self.kv_hq8);
        if block_size != self.block_size || block_id >= self.total_virtual_blocks {
            bail!(
                "Hy41HostKv::copy_virtual_block_host_to_prefix: invalid block {block_id} or block_size {block_size}"
            );
        }
        let src_off = block_id * layer_bytes;
        for (li, layer_buf) in self.host_slab.host_layers.iter().enumerate() {
            let dst = dst_host_buf.byte_add(li * layer_bytes);
            let src = layer_buf.as_host_ptr().byte_add(src_off);
            dst.copy_nonoverlapping::<u8>(src, layer_bytes);
        }
        Ok(HY41_LAYERS * layer_bytes)
    }

    /// Visits each of the 42 layer slices (`block_size * 576 * 2 = 18,432 B`) of virtual
    /// block `block_id` in the authoritative pinned Host pages, in external prefix-page order
    /// (`[layer][block_size][576]`). Read-only, zero-copy, no GPU sync; used by the L3 save
    /// path to hash/write host-resident KV blocks directly without staging copies.
    pub fn visit_virtual_block_host_slices(
        &self,
        block_id: usize,
        mut visit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let layer_bytes = self.block_size * hy41_host_row_bytes(self.kv_fp8, self.kv_hq8);
        if block_id >= self.total_virtual_blocks {
            bail!(
                "Hy41HostKv::visit_virtual_block_host_slices: invalid block {block_id} or block_size {}",
                self.block_size
            );
        }
        let off = block_id * layer_bytes;
        let end = off + layer_bytes;
        for layer_buf in &self.host_slab.host_layers {
            let slice = layer_buf.as_slice();
            let row = slice
                .get(off..end)
                .ok_or_else(|| anyhow::anyhow!("Hy41HostKv: host slab too small for block {block_id}"))?;
            visit(row)?;
        }
        Ok(())
    }

    /// Restores one external prefix page `[layer][block_size][576]` into the
    /// authoritative Host pages of `block_id` and invalidates the Hot directory.
    pub fn copy_prefix_to_virtual_block_host(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        block_size: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let layer_bytes = block_size * hy41_host_row_bytes(self.kv_fp8, self.kv_hq8);
        if block_size != self.block_size || block_id >= self.total_virtual_blocks {
            bail!(
                "Hy41HostKv::copy_prefix_to_virtual_block_host: invalid block {block_id} or block_size {block_size}"
            );
        }
        let dst_off = block_id * layer_bytes;
        for (li, layer_buf) in self.host_slab.host_layers.iter().enumerate() {
            let dst = layer_buf.as_host_mut_ptr().byte_add(dst_off);
            let src = src_host_buf.byte_add(li * layer_bytes);
            dst.copy_nonoverlapping::<u8>(src, layer_bytes);
        }
        // The Hot mirror may hold stale rows for this virtual block after a prefix restore.
        ops_host_kv::clear_hot(&self.desc(), stream)?;
        Ok(HY41_LAYERS * layer_bytes)
    }


    /// Stores a prefix page into the authoritative Host-KV pages for `block_id` without
    /// clearing the hot mirror (used after a Fast Path L3 H2D restore so subsequent background
    /// L3 exports can read the authoritative host bytes).
    pub fn store_prefix_page_to_host(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        block_size: usize,
    ) -> Result<usize> {
        let layer_bytes = block_size * hy41_host_row_bytes(self.kv_fp8, self.kv_hq8);
        if block_size != self.block_size || block_id >= self.total_virtual_blocks {
            bail!(
                "Hy41HostKv::store_prefix_page_to_host: invalid block {block_id} or block_size {block_size}"
            );
        }
        let dst_off = block_id * layer_bytes;
        for (li, layer_buf) in self.host_slab.host_layers.iter().enumerate() {
            let dst = layer_buf.as_host_mut_ptr().byte_add(dst_off);
            let src = src_host_buf.byte_add(li * layer_bytes);
            dst.copy_nonoverlapping::<u8>(src, layer_bytes);
        }
        Ok(HY41_LAYERS * layer_bytes)
    }
}

/// Reads a block from the GPU hot layer slice into an external prefix page (Fast Path
/// eviction) using one async D2H per layer on `dma_stream`.
pub fn copy_hot_block_to_prefix_page(
    hot_layers: &[DeviceBuffer],
    block_id: usize,
    dst_host_buf: HostMutPtr,
    dma_stream: OnecatStream,
) -> Result<usize> {
    let layer_bytes = HY41_LAYER_BLOCK_BYTES;
    for (li, hot) in hot_layers.iter().enumerate() {
        let src = DevicePtr::from_buf_offset(hot, block_id * layer_bytes);
        ops_mem::memcpy_d2h_host_async(
            dst_host_buf.byte_add(li * layer_bytes),
            src,
            layer_bytes,
            dma_stream,
        )?;
    }
    Ok(HY41_LAYERS * layer_bytes)
}

/// Restores an external prefix page into a Fast Path GPU hot block slice (identity
/// mapping) using one async H2D per layer on `dma_stream`.
pub fn copy_prefix_page_to_hot_block(
    hot_layers: &[DeviceBuffer],
    src_host_buf: HostPtr,
    block_id: usize,
    dma_stream: OnecatStream,
) -> Result<usize> {
    let layer_bytes = HY41_LAYER_BLOCK_BYTES;
    for (li, hot) in hot_layers.iter().enumerate() {
        let dst = DeviceMutPtr::from_buf_offset(hot, block_id * layer_bytes);
        ops_mem::memcpy_h2d_host_async(
            dst,
            src_host_buf.byte_add(li * layer_bytes),
            layer_bytes,
            dma_stream,
        )?;
    }
    Ok(HY41_LAYERS * layer_bytes)
}

/// Fast Path HQ8 export: converts the identity-mapped FP16 GPU hot block `block_id` into one
/// contiguous HQ8-like A external prefix/L3 page (`[layer][codes][scales]`, 389,760 B) via
/// the GPU converter op (all 42 layers) on `dma_stream`. The caller records its `done_event`
/// after this returns.
pub fn export_hot_block_to_hq8_page(
    desc: &OnecatHy41HostKvDesc,
    block_id: usize,
    dst_host_page: HostMutPtr,
    dma_stream: OnecatStream,
) -> Result<usize> {
    ops_host_kv::export_hot_to_hq8_page(
        desc,
        block_id as i32,
        dst_host_page.as_mut_ptr(),
        dma_stream,
    )?;
    Ok(HY41_HOST_PAGE_BYTES_HQ8)
}

/// Fast Path HQ8 import: converts one external HQ8-like A prefix/L3 page (`[layer][codes]
/// [scales]`, 389,760 B) into the identity-mapped FP16 GPU hot block `block_id` via the GPU
/// converter op (all 42 layers) on `dma_stream`. HQ8 import takes `block_id` before the
/// page pointer (unlike the FP8 import wrapper). Caller records `done_event` after return.
pub fn import_hq8_page_to_hot_block(
    desc: &OnecatHy41HostKvDesc,
    block_id: usize,
    src_host_page: HostPtr,
    dma_stream: OnecatStream,
) -> Result<usize> {
    ops_host_kv::import_hq8_page_to_hot(
        desc,
        block_id as i32,
        src_host_page.as_ptr(),
        dma_stream,
    )?;
    Ok(HY41_HOST_PAGE_BYTES_HQ8)
}

/// Fast Path FP8 export: converts the identity-mapped FP16 GPU hot block `block_id` into one
/// contiguous FP8 E4M3 external prefix/L3 page (`[layer][block_size][576]`, 387,072 B) via
/// the GPU converter op (all 42 layers) on `dma_stream`. The caller records its `done_event`
/// after this returns.
pub fn export_hot_block_to_fp8_page(
    desc: &OnecatHy41HostKvDesc,
    block_id: usize,
    dst_host_page: HostMutPtr,
    dma_stream: OnecatStream,
) -> Result<usize> {
    ops_host_kv::export_hot_to_fp8_page(
        desc,
        block_id as i32,
        dst_host_page.as_mut_ptr(),
        dma_stream,
    )?;
    Ok(HY41_HOST_PAGE_BYTES_FP8)
}

/// Fast Path FP8 import: converts one external FP8 E4M3 prefix/L3 page (`[layer][block_size]
/// [576]`, 387,072 B) into the identity-mapped FP16 GPU hot block `block_id` via the GPU
/// converter op (all 42 layers) on `dma_stream`. The caller records its `done_event` after
/// this returns.
pub fn import_fp8_page_to_hot_block(
    desc: &OnecatHy41HostKvDesc,
    block_id: usize,
    src_host_page: HostPtr,
    dma_stream: OnecatStream,
) -> Result<usize> {
    ops_host_kv::import_fp8_page_to_hot(
        desc,
        src_host_page.as_ptr(),
        block_id as i32,
        dma_stream,
    )?;
    Ok(HY41_HOST_PAGE_BYTES_FP8)
}


impl Hy41FlashRank {
    /// Whether Active Host KV overflow reads/writes must route through the Host tier.
    #[inline]
    pub(super) fn host_kv_overflow_active(&self) -> bool {
        self.bufs
            .host_kv
            .as_ref()
            .is_some_and(Hy41HostKv::is_overflow_active)
    }

    /// Latent KV scatter: original GPU kernel on the zero-overhead Fast Path, Host-tier
    /// write (Host page + optional single-token hot mirror) when overflow is active.
    pub(super) fn kv_scatter_latent(
        &self,
        layer: usize,
        src: DevicePtr,
        slot_mapping: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_overflow_active()
        {
            // Multi-token scatters (prefill chunks, DFly draft/verify) also promote the
            // recent-block tail into the hot mirror via allow_hot=true; the kernel keeps the
            // tail's off==0 rows as the block copy source and mirrors continuation rows whose
            // hot tag matches. Host pages remain authoritative and are always written.
            return hk.scatter(layer, src, slot_mapping, num_tokens, true, stream);
        }
        kv_scatter_fp16(
            &OnecatHy41KvScatterDesc {
                src: src.as_ptr(),
                slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
                cache: self.bufs.kv_cache[layer].as_mut_ptr(),
                num_tokens,
                num_slots: self.bufs.kv_num_slots as i32,
            },
            stream,
        )
    }

    /// Latent KV dense gather `[start_pos, seq_len)`: original GPU kernel on Fast Path,
    /// hot-or-Host row resolution when overflow is active.
    pub(super) fn kv_gather_latent(
        &self,
        layer: usize,
        block_table: DevicePtr,
        out: DeviceMutPtr,
        seq_len: i32,
        start_pos: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_overflow_active()
        {
            return hk.gather(layer, block_table, out, seq_len, start_pos, stream);
        }
        kv_gather_fp16(
            &OnecatHy41KvGatherDesc {
                cache: self.bufs.kv_cache[layer].as_ptr(),
                block_table: block_table.as_typed_ptr::<i32>(),
                out: out.as_mut_ptr(),
                block_size: self.bufs.block_size as i32,
                seq_len,
                start_pos,
                num_slots: self.bufs.kv_num_slots as i32,
            },
            stream,
        )
    }

    /// Latent KV sparse gather at `positions[0..count)`: original GPU kernel on Fast
    /// Path, hot-or-Host row resolution when overflow is active.
    pub(super) fn kv_gather_sparse_latent(
        &self,
        layer: usize,
        block_table: DevicePtr,
        positions: DevicePtr,
        out: DeviceMutPtr,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_overflow_active()
        {
            return hk.gather_sparse(layer, block_table, positions, out, count, stream);
        }
        kv_gather_sparse_fp16(
            &OnecatHy41KvGatherSparseDesc {
                cache: self.bufs.kv_cache[layer].as_ptr(),
                block_table: block_table.as_typed_ptr::<i32>(),
                positions: positions.as_typed_ptr::<i32>(),
                out: out.as_mut_ptr(),
                count,
                block_size: self.bufs.block_size as i32,
                num_slots: self.bufs.kv_num_slots as i32,
            },
            stream,
        )
    }
}

#[cfg(test)]
#[path = "tiered_kv_tests.rs"]
mod tests;
