// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Hy4.1-flash hybrid packer: original-precision `rest.safetensors`
// replicated emission (BF16 -> FP16, F32 -> FP32, I32 -> INT32; vision/DFly filtered).
// DFly tensors are always skipped here and emitted by `pack_hy41_dfly` when `include_dfly`
// is enabled (replicated + TP-sharded).

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::safetensors::bf16_to_fp16_vec;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::onecw_writer::OnecwWriter;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RestEmitStats {
    pub(crate) emitted: usize,
    pub(crate) omitted_vision: usize,
    pub(crate) omitted_dfly: usize,
}

pub(crate) fn is_vision_key(name: &str) -> bool {
    name.starts_with("vit.")
}

pub(crate) fn is_dfly_key(name: &str) -> bool {
    name.starts_with("model.dfly_layers.")
        || name.starts_with("model.dfly_")
        || name.starts_with("model.mtp_fusion.")
        || name.starts_with("model.logit_correction.")
        || name.starts_with("model.confidence_head.")
        || name.starts_with("mtp_fusion.")
}

/// Emits all non-vision/non-DFly `rest.safetensors` tensors as replicated `.1cw` tensors
/// preserving original HF names (with original `F32`/`I32` precision and `BF16 -> FP16`).
/// DFly tensors are never handled here: they are counted as omitted when `include_dfly` is
/// false and emitted by `pack_hy41_dfly` (replicated + sharded) when it is true.
pub(crate) fn emit_rest_replicated(
    writers: &mut [OnecwWriter],
    rest_path: &Path,
    include_vision: bool,
    include_dfly: bool,
) -> Result<RestEmitStats> {
    let store = RawSafetensorsStore::open(rest_path)
        .with_context(|| format!("failed to open '{}'", rest_path.display()))?;
    let mut stats = RestEmitStats::default();
    for key in store.keys() {
        if !include_vision && is_vision_key(key) {
            stats.omitted_vision += 1;
            continue;
        }
        if is_dfly_key(key) {
            if !include_dfly {
                stats.omitted_dfly += 1;
            }
            continue;
        }
        let meta = store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing metadata for rest tensor '{key}'"))?;
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        let raw = store
            .read_tensor(key)
            .with_context(|| format!("failed to read rest tensor '{key}'"))?;
        let (out, dtype) = match meta.dtype {
            RawStDtype::Bf16 => (bf16_to_fp16_vec(&raw)?, "fp16"),
            RawStDtype::F16 => (raw, "fp16"),
            RawStDtype::F32 => (raw, "fp32"),
            RawStDtype::I32 => (raw, "int32"),
            other => bail!(
                "unsupported rest.safetensors dtype {other:?} for tensor '{key}' (expected BF16/F16/F32/I32)"
            ),
        };
        let nbytes = out.len() as u64;
        for w in writers.iter_mut() {
            let data = if w.omits_replicated_bytes() {
                None
            } else {
                Some(out.as_slice())
            };
            w.add_tensor(
                key.clone(),
                data,
                dtype,
                "row_major",
                shape.clone(),
                nbytes,
                true,
                1.0,
                false,
            )?;
        }
        stats.emitted += 1;
    }
    Ok(stats)
}
