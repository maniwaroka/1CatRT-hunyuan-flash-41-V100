// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash DFly2.1 drafter weight emission (TP-sharded + replicated).
//
// The 91 `model.dfly_layers.*` tensors live in the hybrid `rest.safetensors` (BF16). When
// `include_dfly` is enabled the packer emits:
//   * replicated (phase 1): q_a_proj, kv_a_proj_with_mqa, all norms, `mtp_fusion.*`,
//     `logit_correction.*` (with `slot_scale` as F32), `confidence_head.*`, `final_norm`,
//     and `self_attn.learnable_sink_param` converted BF16 -> F32 (target parity).
//   * TP-sharded (phase 2), matching the target's column/row-parallel layout:
//       rows / tp:  q_b_proj [8192,1024], kv_b_proj [14336,512], linear_gate [8192,3072],
//                   mlp.gate_proj / mlp.up_proj [9216,3072]
//       cols / tp:  o_proj [3072,8192], mlp.down_proj [3072,9216]
// This keeps the per-rank arena delta at ~532 MB (vs 1.7 GB fully replicated).

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::gguf_dequant::bf16_to_f32;
use crate::safetensors::bf16_to_fp16_vec;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::onecw_writer::OnecwWriter;

use super::rest::is_dfly_key;

pub(crate) const DFLY_LAYERS: usize = 5;
/// Total DFly tensors expected in the official Hy4.1-flash hybrid pack.
pub(crate) const DFLY_TENSOR_COUNT: usize = 91;
pub(crate) const DFLY_TOTAL_HEADS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DflyShard {
    /// Emitted in the replicated phase as FP16.
    ReplicatedF16,
    /// Emitted in the replicated phase as FP32 (BF16 -> F32): sink params, slot_scale.
    ReplicatedF32,
    /// Column-parallel linear (`W [n, k]`): rows split across TP ranks.
    Rows,
    /// Row-parallel linear (`W [n, k]`): columns split across TP ranks.
    Cols,
}

/// Classifies a DFly tensor name into its pack sharding mode.
/// Returns `None` for non-DFly names; fails closed on unknown DFly names.
pub(crate) fn classify_dfly_key(name: &str) -> Result<Option<DflyShard>> {
    if !is_dfly_key(name) {
        return Ok(None);
    }
    let rest = name
        .strip_prefix("model.dfly_layers.")
        .ok_or_else(|| anyhow::anyhow!("DFly tensor '{name}' lacks the model.dfly_layers. prefix"))?;
    let mode = if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        let (idx_str, suffix_dot) = rest
            .split_once('.')
            .ok_or_else(|| anyhow::anyhow!("DFly tensor '{name}' has no layer suffix"))?;
        if idx_str.len() != 1 || !idx_str.as_bytes()[0].is_ascii_digit() {
            bail!("DFly tensor '{name}' has an invalid layer index");
        }
        let idx = idx_str.as_bytes()[0] - b'0';
        if idx as usize >= DFLY_LAYERS {
            bail!("DFly tensor '{name}' layer index {idx} >= {DFLY_LAYERS}");
        }
        match suffix_dot {
            "self_attn.q_b_proj.weight"
            | "self_attn.kv_b_proj.weight"
            | "self_attn.linear_gate.weight"
            | "mlp.gate_proj.weight"
            | "mlp.up_proj.weight" => DflyShard::Rows,
            "self_attn.o_proj.weight" | "mlp.down_proj.weight" => DflyShard::Cols,
            "self_attn.learnable_sink_param" => DflyShard::ReplicatedF32,
            "input_layernorm.weight"
            | "post_attention_layernorm.weight"
            | "self_attn.q_a_proj.weight"
            | "self_attn.q_a_layernorm.weight"
            | "self_attn.kv_a_proj_with_mqa.weight"
            | "self_attn.kv_a_layernorm.weight"
            | "self_attn.post_proj_norm.weight" => DflyShard::ReplicatedF16,
            other => bail!("unknown DFly layer tensor '{name}' (suffix '{other}')"),
        }
    } else {
        match rest {
            "mtp_fusion.enorm.weight"
            | "mtp_fusion.hnorm.weight"
            | "mtp_fusion.eh_proj.weight"
            | "mtp_fusion.gate"
            | "mtp_fusion.gate1"
            | "mtp_fusion.gate2"
            | "logit_correction.embed_norm.weight"
            | "logit_correction.hidden_norm.weight"
            | "logit_correction.gate_proj.weight"
            | "logit_correction.up_proj.weight"
            | "logit_correction.down_proj.weight"
            | "logit_correction.out_proj.weight"
            | "confidence_head.proj.weight"
            | "confidence_head.proj.bias"
            | "final_norm.weight" => DflyShard::ReplicatedF16,
            "logit_correction.slot_scale" => DflyShard::ReplicatedF32,
            other => bail!("unknown DFly tensor '{name}' (suffix '{other}')"),
        }
    };
    Ok(Some(mode))
}

fn read_store(rest_path: &Path) -> Result<RawSafetensorsStore> {
    RawSafetensorsStore::open(rest_path)
        .with_context(|| format!("failed to open '{}'", rest_path.display()))
}

fn raw_bits_to_f32_vec(raw: &[u8], dtype: RawStDtype, name: &str) -> Result<Vec<u8>> {
    match dtype {
        RawStDtype::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("DFly tensor '{name}' has an odd BF16 byte length");
            }
            let mut out = Vec::with_capacity((raw.len() / 2) * 4);
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.extend_from_slice(&bf16_to_f32(bits).to_le_bytes());
            }
            Ok(out)
        }
        RawStDtype::F32 => Ok(raw.to_vec()),
        other => bail!("DFly tensor '{name}' expected BF16/F32 for F32 emission, got {other:?}"),
    }
}

/// Emits every replicated DFly tensor during the replicated phase.
/// Returns the number of replicated tensors emitted.
pub(crate) fn emit_dfly_replicated(
    writers: &mut [OnecwWriter],
    rest_path: &Path,
) -> Result<usize> {
    let store = read_store(rest_path)?;
    let mut emitted = 0usize;
    for key in store.keys() {
        let Some(mode) = classify_dfly_key(key)? else {
            continue;
        };
        if matches!(mode, DflyShard::Rows | DflyShard::Cols) {
            continue;
        }
        let meta = store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing metadata for rest tensor '{key}'"))?;
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        let raw = store
            .read_tensor(key)
            .with_context(|| format!("failed to read rest tensor '{key}'"))?;
        let (out, dtype) = match mode {
            DflyShard::ReplicatedF32 => (raw_bits_to_f32_vec(&raw, meta.dtype, key)?, "fp32"),
            DflyShard::ReplicatedF16 => match meta.dtype {
                RawStDtype::Bf16 => (bf16_to_fp16_vec(&raw)?, "fp16"),
                RawStDtype::F16 => (raw, "fp16"),
                other => bail!(
                    "DFly tensor '{key}' expected BF16/F16 for FP16 emission, got {other:?}"
                ),
            },
            DflyShard::Rows | DflyShard::Cols => unreachable!(),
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
        emitted += 1;
    }
    Ok(emitted)
}

fn shard_rows(
    raw: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    rank: usize,
    tp: usize,
) -> Result<Vec<u8>> {
    if !rows.is_multiple_of(tp) {
        bail!("rows {rows} not divisible by tp {tp}");
    }
    let row_bytes = cols
        .checked_mul(elem_bytes)
        .ok_or_else(|| anyhow::anyhow!("row byte overflow"))?;
    let rows_local = rows / tp;
    let start = rank * rows_local * row_bytes;
    let end = start + rows_local * row_bytes;
    if end > raw.len() {
        bail!("row shard [{start}, {end}) exceeds tensor bytes {}", raw.len());
    }
    Ok(raw[start..end].to_vec())
}

fn shard_cols(
    raw: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    rank: usize,
    tp: usize,
) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(tp) {
        bail!("cols {cols} not divisible by tp {tp}");
    }
    let row_bytes = cols * elem_bytes;
    if raw.len() != rows * row_bytes {
        bail!(
            "tensor bytes {} != rows*cols*elem {}",
            raw.len(),
            rows * row_bytes
        );
    }
    let cols_local = cols / tp;
    let bytes_local = cols_local * elem_bytes;
    let col_off = rank * bytes_local;
    let mut out = Vec::with_capacity(rows * bytes_local);
    for r in 0..rows {
        let src = r * row_bytes + col_off;
        out.extend_from_slice(&raw[src..src + bytes_local]);
    }
    Ok(out)
}

/// Emits every TP-sharded DFly tensor during the sharded phase.
/// Returns the number of sharded tensors emitted (per rank).
pub(crate) fn emit_dfly_sharded(
    writers: &mut [OnecwWriter],
    rest_path: &Path,
    tp: usize,
) -> Result<usize> {
    if tp == 0 || DFLY_TOTAL_HEADS % tp != 0 {
        bail!("DFly sharding requires tp dividing {DFLY_TOTAL_HEADS} (got tp={tp})");
    }
    let store = read_store(rest_path)?;
    let mut emitted = 0usize;
    for key in store.keys() {
        let Some(mode) = classify_dfly_key(key)? else {
            continue;
        };
        if matches!(mode, DflyShard::ReplicatedF16 | DflyShard::ReplicatedF32) {
            continue;
        }
        let meta = store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing metadata for rest tensor '{key}'"))?;
        if meta.shape.len() != 2 {
            bail!(
                "DFly sharded tensor '{key}' expected 2-D shape, got {:?}",
                meta.shape
            );
        }
        let (n, k) = (meta.shape[0], meta.shape[1]);
        let shape = match mode {
            DflyShard::Rows => {
                if !n.is_multiple_of(tp) {
                    bail!("DFly tensor '{key}' rows {n} not divisible by tp {tp}");
                }
                vec![(n / tp) as i64, k as i64]
            }
            DflyShard::Cols => {
                if !k.is_multiple_of(tp) {
                    bail!("DFly tensor '{key}' cols {k} not divisible by tp {tp}");
                }
                vec![n as i64, (k / tp) as i64]
            }
            DflyShard::ReplicatedF16 | DflyShard::ReplicatedF32 => unreachable!(),
        };
        let raw = store
            .read_tensor(key)
            .with_context(|| format!("failed to read rest tensor '{key}'"))?;
        let f16 = match meta.dtype {
            RawStDtype::Bf16 => bf16_to_fp16_vec(&raw)?,
            RawStDtype::F16 => raw,
            other => bail!("DFly sharded tensor '{key}' expected BF16/F16, got {other:?}"),
        };
        for (rank, w) in writers.iter_mut().enumerate() {
            let shard = match mode {
                DflyShard::Rows => shard_rows(&f16, n, k, 2, rank, tp)?,
                DflyShard::Cols => shard_cols(&f16, n, k, 2, rank, tp)?,
                _ => unreachable!(),
            };
            let nbytes = shard.len() as u64;
            w.add_tensor(
                key.clone(),
                Some(&shard),
                "fp16",
                "row_major",
                shape.clone(),
                nbytes,
                false,
                1.0,
                false,
            )?;
        }
        emitted += 1;
    }
    Ok(emitted)
}

/// Counts the DFly tensors present in `rest.safetensors` and validates the full 91-tensor set
/// when DFly weights are expected.
pub(crate) fn validate_dfly_set(rest_path: &Path) -> Result<usize> {
    let store = read_store(rest_path)?;
    let mut count = 0usize;
    for key in store.keys() {
        if classify_dfly_key(key)?.is_some() {
            count += 1;
        }
    }
    if count != DFLY_TENSOR_COUNT {
        bail!("DFly pack requires {DFLY_TENSOR_COUNT} model.dfly_layers.* tensors, found {count}");
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_covers_layer_and_global_sharding() {
        assert_eq!(
            classify_dfly_key("model.dfly_layers.0.self_attn.q_b_proj.weight").unwrap(),
            Some(DflyShard::Rows)
        );
        assert_eq!(
            classify_dfly_key("model.dfly_layers.4.mlp.down_proj.weight").unwrap(),
            Some(DflyShard::Cols)
        );
        assert_eq!(
            classify_dfly_key("model.dfly_layers.2.self_attn.learnable_sink_param").unwrap(),
            Some(DflyShard::ReplicatedF32)
        );
        assert_eq!(
            classify_dfly_key("model.dfly_layers.logit_correction.slot_scale").unwrap(),
            Some(DflyShard::ReplicatedF32)
        );
        assert_eq!(
            classify_dfly_key("model.dfly_layers.mtp_fusion.gate1").unwrap(),
            Some(DflyShard::ReplicatedF16)
        );
        assert_eq!(classify_dfly_key("model.layers.0.mlp.gate.weight").unwrap(), None);
        assert!(classify_dfly_key("model.dfly_layers.0.unknown.weight").is_err());
        assert!(classify_dfly_key("model.dfly_layers.5.mlp.up_proj.weight").is_err());
    }

    #[test]
    fn row_and_col_shards_reconstruct_the_source_matrix() {
        // 4x6 matrix with unique u16 values (treat as FP16 payload for layout testing).
        let (rows, cols) = (4usize, 6usize);
        let src: Vec<u16> = (0..(rows * cols) as u16).collect();
        let raw: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tp = 2usize;
        let mut row_parts = Vec::new();
        let mut col_parts = Vec::new();
        for rank in 0..tp {
            row_parts.push(shard_rows(&raw, rows, cols, 2, rank, tp).unwrap());
            col_parts.push(shard_cols(&raw, rows, cols, 2, rank, tp).unwrap());
        }
        // Row shards concatenate to the source.
        let row_join: Vec<u8> = row_parts.concat();
        assert_eq!(row_join, raw);
        // Column shards interleave back to the source row by row.
        assert_eq!(row_parts[0].len(), 2 * 6 * 2);
        assert_eq!(col_parts[0].len(), 4 * 3 * 2);
        let mut rebuilt = vec![0u8; raw.len()];
        let half = 3 * 2;
        for r in 0..rows {
            let dst = r * cols * 2;
            rebuilt[dst..dst + half].copy_from_slice(&col_parts[0][r * half..(r + 1) * half]);
            rebuilt[dst + half..dst + 2 * half]
                .copy_from_slice(&col_parts[1][r * half..(r + 1) * half]);
        }
        assert_eq!(rebuilt, raw);
        assert!(shard_rows(&raw, rows, cols, 2, 0, 3).is_err());
        assert!(shard_cols(&raw, rows, cols, 2, 0, 4).is_err());
    }
}
