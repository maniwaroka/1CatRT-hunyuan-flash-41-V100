// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Safe wrappers for compressed IndexPool kernels (pooled
// keys, per-head score accumulation, causal top-pool selection, sparse latent
// KV gather) used by deepseek_sparse_attention layers beyond 2048 tokens.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatHy41DflyUnionDesc, OnecatHy41IndexerPoolDesc, OnecatHy41IndexerScoreDesc,
    OnecatHy41IndexerScoreFusedDesc, OnecatHy41IndexerScoreHmmaDesc,
    OnecatHy41IndexerSelectDesc,
    OnecatHy41KvGatherSparseDesc, OnecatStream,
};
use onecat_sys::{check, ffi};

#[inline]
pub fn indexer_pool_fp16(desc: &OnecatHy41IndexerPoolDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_indexer_pool_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn indexer_score_accum_fp32(
    desc: &OnecatHy41IndexerScoreDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_indexer_score_accum_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn indexer_score_fused_fp32(
    desc: &OnecatHy41IndexerScoreFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_indexer_score_fused_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn indexer_score_hmma_fp16(
    desc: &OnecatHy41IndexerScoreHmmaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_indexer_score_hmma_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn indexer_select_fp16(
    desc: &OnecatHy41IndexerSelectDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_indexer_select_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn kv_gather_sparse_fp16(
    desc: &OnecatHy41KvGatherSparseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_kv_gather_sparse_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dfly_union_indices(
    desc: &OnecatHy41DflyUnionDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_dfly_union_indices(desc, stream) })?;
    Ok(())
}
