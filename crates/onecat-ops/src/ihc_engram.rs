// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Safe wrappers for iHC (multi-stream hyper-connection) and
// Engram (int8 row table prepare / injection) SM70 ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatEngramInjectDesc, OnecatIhcHeadDesc, OnecatIhcPostDesc, OnecatIhcPreDesc, OnecatStream,
};
use onecat_sys::{check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn ihc_pre_fp16(desc: &OnecatIhcPreDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ihc_pre_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ihc_post_fp16(desc: &OnecatIhcPostDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ihc_post_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ihc_head_fp16(desc: &OnecatIhcHeadDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ihc_head_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn engram_prepare_rows_fp16(
    raw_rows: DevicePtr,
    head_norms: DevicePtr,
    token_valid: DevicePtr,
    out: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_engram_prepare_rows_fp16(
            raw_rows.as_ptr().cast::<u8>(),
            head_norms.as_ptr(),
            token_valid.as_typed_ptr::<i32>(),
            out.as_mut_ptr(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn engram_inject_fp16(desc: &OnecatEngramInjectDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_engram_inject_fp16(desc, stream) })?;
    Ok(())
}
