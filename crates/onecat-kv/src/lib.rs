// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unified Paged KV Cache, UnifiedRadixCache (FlashStates Unit Eviction) & Hybrid State Pool.

pub mod backing;
pub mod block_pool;
pub mod dp_radix;
pub mod hicache;
mod hicache_pool;
pub mod l3_disk;
pub mod l3_format;
pub mod l3_nvme;
pub mod l3_pool;
mod pd_reserve;
mod prefix_policy;
pub mod prefix_state;
pub mod ssm_pool;
pub mod state_tier;
pub mod unified_radix;

/// Backwards-compatible module path alias for [`unified_radix`].
pub use unified_radix as radix_cache;

pub use backing::{BlockTierState, KvBackingStore};
pub use block_pool::{PagedKvPool, PrefixMatch};
pub use dp_radix::{CrossDpKvMigratePlan, DpPrefixDirectory, DpRoutingDecision, DpRoutingPolicy};
pub use hicache::{
    DEFAULT_HICACHE_MAX_BYTES, HICACHE_DROP_GDN_ONLY_L1_BLOCK, HICACHE_SKIP_KV_EVICT_L1_BLOCK,
    HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp, L2HostHiCache, PrefixL2Match,
};
pub use l3_nvme::{L3NvmeDemoteOp, L3NvmeKvCache, L3NvmeMetrics, L3NvmePromoteOp};
pub use l3_disk::{
    L3ChainState, L3DiskCache, L3LoadPlan, L3PrefixMetrics, L3ResolvedEntry, L3SavePlan,
    L3StoreConfig, L3WriteRequest, L3WriteReservation,
};
pub use l3_format::{
    L3_DISK_FORMAT_VERSION, L3_DISK_FORMAT_VERSION_LEGACY, L3EntryMeta, L3_FLAG_KV_SHARED,
    L3_FLAG_STATE_SHARED, L3RankSum, L3_SUM_FILE_BYTES, Xxh64, hash_file, l3_entry_bytes,
    l3_entry_bytes_for, l3_entry_dir, l3_kv_rank_path, l3_meta_file_bytes, l3_state_rank_path,
    l3_sum_rank_path, l3_tmp_dir, read_rank_sum, write_rank_sum, xxh64,
};
pub use pd_reserve::RemoteReserveResult;
pub use prefix_state::{
    CheckpointTier, DetachedStateEviction, HybridCacheTierMetrics, HybridCheckpointLevel,
    HybridPrefixCache, HybridPrefixEntry, HybridStateKind, PrefixCacheStats, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};
pub use ssm_pool::GdnStatePool;
pub use state_tier::{
    L2StateCache, L2StateEntry, L2StateMetrics, StateL2DemoteOp, StateL2PromoteOp,
};
pub use unified_radix::{
    EvictedBlocks, NodeId, PrefixKey, PrefixToken, RadixCache, RadixMatch, UnifiedRadixCache,
    UnitEvictionStats, lora_adapter_hash, mix_image_patch_hash, root_prefix_seed,
};
