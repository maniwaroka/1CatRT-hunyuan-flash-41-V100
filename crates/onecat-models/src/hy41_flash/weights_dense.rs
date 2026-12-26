// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash dense projection binding: native HQ8-32M (`hq8_wht32`
// INT8 codes + separate FP16 per-32 scales) or legacy M1 inverse-WHT FP16 shards.

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatDtype, OnecatQuantLayout};
use onecat_weights::WeightArena;

use crate::LinearWeight;

use super::types::Hy41Linear;

#[derive(Debug, Default)]
pub(super) struct DenseCounts {
    pub(super) hq8: usize,
    pub(super) fp16: usize,
}

fn req<'a>(
    arena: &'a WeightArena,
    name: &str,
) -> Result<(&'a onecat_weights::LoadedTensor, DevicePtr)> {
    let (meta, raw) = arena
        .get(name)
        .map_err(|e| anyhow::anyhow!("Hy4.1 missing tensor '{name}': {e}"))?;
    Ok((meta, DevicePtr::from_raw(raw)))
}

fn expect_dtype(meta: &onecat_weights::LoadedTensor, name: &str, dtype: OnecatDtype) -> Result<()> {
    if meta.dtype != dtype {
        bail!(
            "Hy4.1 tensor '{name}' expected dtype {dtype:?}, got {:?}",
            meta.dtype
        );
    }
    Ok(())
}

fn expect_shape(meta: &onecat_weights::LoadedTensor, name: &str, shape: &[usize]) -> Result<()> {
    let got: Vec<i64> = meta.shape.clone();
    let want: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    if got != want {
        bail!("Hy4.1 tensor '{name}' expected shape {want:?}, got {got:?}");
    }
    Ok(())
}

fn fp16_ptr(arena: &WeightArena, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let (meta, ptr) = req(arena, name)?;
    expect_dtype(meta, name, OnecatDtype::ONECAT_DTYPE_FP16)?;
    expect_shape(meta, name, shape)?;
    Ok(ptr)
}

/// Binds a dense projection by its original HF weight name (e.g. `lm_head.weight`,
/// `model.layers.L.self_attn.q_b_proj.weight`). Native HQ8 packs store INT8 codes under that
/// name (`dtype = hq8`, `layout = hq8_wht32`) plus a separate FP16 per-32-block scales tensor
/// `<prefix>.hq8_scales` shaped `[n, k/32]`; legacy M1 packs store FP16 under the same name.
/// Both forms are validated strictly and bound to the matching `LinearWeight` backend.
pub(super) fn lin_dense(
    arena: &WeightArena,
    weight_name: &str,
    n: usize,
    k: usize,
    bias: Option<&str>,
    counts: &mut DenseCounts,
) -> Result<Hy41Linear> {
    let (meta, ptr) = req(arena, weight_name)?;
    expect_shape(meta, weight_name, &[n, k])?;
    let bias_ptr = match bias {
        Some(b) => fp16_ptr(arena, b, &[n])?,
        None => DevicePtr::null(),
    };
    let weight = match meta.dtype {
        OnecatDtype::ONECAT_DTYPE_HQ8 => {
            if meta.layout != OnecatQuantLayout::ONECAT_LAYOUT_HQ8_WHT32 {
                bail!(
                    "Hy4.1 HQ8 tensor '{weight_name}' expected layout HQ8_WHT32, got {:?}",
                    meta.layout
                );
            }
            if n == 0 || k == 0 || !k.is_multiple_of(32) {
                bail!(
                    "Hy4.1 HQ8 tensor '{weight_name}' shape [{n}, {k}] unsupported (k must be a positive multiple of 32)"
                );
            }
            let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let scale_name = format!("{prefix}.hq8_scales");
            let (s_meta, s_ptr) = req(arena, &scale_name)?;
            expect_dtype(s_meta, &scale_name, OnecatDtype::ONECAT_DTYPE_FP16)?;
            expect_shape(s_meta, &scale_name, &[n, k / 32])?;
            counts.hq8 += 1;
            LinearWeight::Hq8 {
                codes: ptr,
                scales: s_ptr,
                n: n as i32,
                k: k as i32,
            }
        }
        OnecatDtype::ONECAT_DTYPE_FP16 => {
            counts.fp16 += 1;
            LinearWeight::Fp16 {
                weight: ptr,
                n: n as i32,
                k: k as i32,
            }
        }
        other => {
            bail!("Hy4.1 dense tensor '{weight_name}' expected HQ8 or FP16 dtype, got {other:?}")
        }
    };
    Ok(Hy41Linear::new(weight, bias_ptr))
}
