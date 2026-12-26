// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Safe wrappers for the Hy4.1-flash Active Host KV tier ops.

use anyhow::Result;
use onecat_sys::ffi::{self, OnecatHy41HostKvDesc, OnecatStream};
use onecat_sys::check;

/// Copies the identity-mapped GPU hot slots `[0..hot_capacity)` into Host pages and
/// clears the hot directory (one-time Fast Path -> Overflow transition).
#[inline]
pub fn seed(desc: &OnecatHy41HostKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_host_kv_seed(desc, stream) })?;
    Ok(())
}

/// Clears all hot tags (pool drained back to the identity Fast Path).
#[inline]
pub fn clear_hot(desc: &OnecatHy41HostKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_host_kv_clear_hot(desc, stream) })?;
    Ok(())
}

/// Overflow write of `num_tokens` latent rows to authoritative Host pages (and,
/// with `allow_hot`, a single-token hot-cache mirror).
#[inline]
pub fn scatter(
    desc: &OnecatHy41HostKvDesc,
    layer: i32,
    src: *const std::ffi::c_void,
    slot_mapping: *const i32,
    num_tokens: i32,
    allow_hot: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hy41_host_kv_scatter(
            desc,
            layer,
            src,
            slot_mapping,
            num_tokens,
            i32::from(allow_hot),
            stream,
        )
    })?;
    Ok(())
}

/// Overflow dense gather reading hot-or-Host rows for `[start_pos, seq_len)`.
#[inline]
pub fn gather(
    desc: &OnecatHy41HostKvDesc,
    layer: i32,
    block_table: *const i32,
    out: *mut std::ffi::c_void,
    seq_len: i32,
    start_pos: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hy41_host_kv_gather(desc, layer, block_table, out, seq_len, start_pos, stream)
    })?;
    Ok(())
}

/// Overflow sparse gather reading hot-or-Host rows at `positions[0..count)`.
#[inline]
pub fn gather_sparse(
    desc: &OnecatHy41HostKvDesc,
    layer: i32,
    block_table: *const i32,
    positions: *const i32,
    out: *mut std::ffi::c_void,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hy41_host_kv_gather_sparse(
            desc, layer, block_table, positions, out, count, stream,
        )
    })?;
    Ok(())
}

/// Fast-path L3/prefix export: converts one FP16 GPU hot block (`block_id` slot in
/// `desc->layer_hot_ptrs`) into a contiguous FP8 E4M3 page
/// `[num_layers][block_size][latent_dim]` at pinned UVA host `dst_host_page`.
/// Asynchronous on `stream`; the caller records its completion event.
#[inline]
pub fn export_hot_to_fp8_page(
    desc: &OnecatHy41HostKvDesc,
    block_id: i32,
    dst_host_page: *mut std::ffi::c_void,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_kv_export_hot_to_fp8_page(desc, block_id, dst_host_page, stream) })?;
    Ok(())
}

/// Fast-path L3/prefix import: converts a contiguous pinned FP8 E4M3 page
/// `[num_layers][block_size][latent_dim]` at UVA host `src_host_page` into FP16
/// rows in the GPU hot block `block_id` (`desc->layer_hot_ptrs`).
/// Asynchronous on `stream`; the caller records its completion event.
#[inline]
pub fn import_fp8_page_to_hot(
    desc: &OnecatHy41HostKvDesc,
    src_host_page: *const std::ffi::c_void,
    block_id: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_kv_import_fp8_page_to_hot(desc, src_host_page, block_id, stream) })?;
    Ok(())
}

/// Fast-path L3/prefix export: converts one FP16 GPU hot block (`block_id` slot in
/// `desc->layer_hot_ptrs`) into a contiguous HQ8-like-A page
/// `[num_layers][codes block_size*576 int8][scales block_size*2 fp16]` at pinned
/// UVA host `dst_host_page` (42*16*580 = 389,760 B for Hy4.1).
/// Asynchronous on `stream`; the caller records its completion event.
#[inline]
pub fn export_hot_to_hq8_page(
    desc: &OnecatHy41HostKvDesc,
    block_id: i32,
    dst_host_page: *mut std::ffi::c_void,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_kv_export_hot_to_hq8_page(desc, block_id, dst_host_page, stream) })?;
    Ok(())
}

/// Fast-path L3/prefix import: converts a contiguous pinned HQ8-like-A page
/// `[num_layers][codes block_size*576 int8][scales block_size*2 fp16]` at UVA host
/// `src_host_page` into FP16 rows in the GPU hot block `block_id`.
/// Asynchronous on `stream`; the caller records its completion event.
#[inline]
pub fn import_hq8_page_to_hot(
    desc: &OnecatHy41HostKvDesc,
    block_id: i32,
    src_host_page: *const std::ffi::c_void,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hy41_kv_import_hq8_page_to_hot(desc, block_id, src_host_page, stream) })?;
    Ok(())
}
