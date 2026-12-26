// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash hybrid packer: HQ8-32M (`dense.hq8`) reader, native HQ8
// TP-shard emission (INT8 codes + separate FP16 per-32 scales, WHT-32 layout) or the legacy
// exact inverse-WHT-32 dequantization to FP16, plus replicated/sharded `.1cw` emission.

use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::onecw_writer::OnecwWriter;

use super::hq8::{Hy41DenseMode, emit_hq8_replicated, emit_hq8_sharded};

/// `1 / sqrt(32)` rounded to float32 (`0x3e3504f3`), matching the `hq8_convert.py` reference.
pub(crate) const INV_SQRT32: f32 = 0.176_776_695_296_636_87;

/// Normalized Walsh-Hadamard transform of one 32-element block (five butterfly stages
/// `bit = 1, 2, 4, 8, 16`, then multiply by `1 / sqrt(32)`), matching `wht32_f32` in float32.
#[inline]
pub(crate) fn wht32_inplace(v: &mut [f32; 32]) {
    let mut bit = 1usize;
    while bit < 32 {
        let span = bit * 2;
        let mut base = 0usize;
        while base < 32 {
            for j in 0..bit {
                let a = v[base + j];
                let b = v[base + bit + j];
                v[base + j] = a + b;
                v[base + bit + j] = a - b;
            }
            base += span;
        }
        bit = span;
    }
    let scale = INV_SQRT32;
    for x in v.iter_mut() {
        *x *= scale;
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct DenseEntry {
    pub(crate) name: String,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) codes_off: u64,
    pub(crate) scales_off: u64,
    pub(crate) codes_bytes: u64,
    pub(crate) scales_bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct DenseManifest {
    pub(crate) magic: String,
    pub(crate) header_bytes: u64,
    pub(crate) bytes: u64,
    pub(crate) count: usize,
    pub(crate) entries: Vec<DenseEntry>,
}

/// Parsed `dense.hq8` 64-byte header (`HQ8PACK1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DenseHeader {
    pub(crate) version: u32,
    pub(crate) header_bytes: u32,
    pub(crate) n_entries: u32,
    pub(crate) flags: u32,
    pub(crate) data_offset: u64,
    pub(crate) data_bytes: u64,
    pub(crate) total_bytes: u64,
    pub(crate) wht_group: u32,
    pub(crate) block_size: u32,
    pub(crate) codec: u32,
}

pub(crate) fn parse_dense_header(buf: &[u8; 64]) -> Result<DenseHeader> {
    if &buf[0..8] != b"HQ8PACK1" {
        bail!(
            "dense.hq8 magic mismatch: expected HQ8PACK1, got {:?}",
            &buf[0..8]
        );
    }
    let u32_at =
        |off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
    let u64_at = |off: usize| {
        u64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ])
    };
    Ok(DenseHeader {
        version: u32_at(8),
        header_bytes: u32_at(12),
        n_entries: u32_at(16),
        flags: u32_at(20),
        data_offset: u64_at(24),
        data_bytes: u64_at(32),
        total_bytes: u64_at(40),
        wht_group: u32_at(48),
        block_size: u32_at(52),
        codec: u32_at(56),
    })
}

pub(crate) fn load_dense_manifest(
    dense_path: &Path,
    manifest_path: &Path,
) -> Result<(DenseManifest, DenseHeader)> {
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read '{}'", manifest_path.display()))?;
    let manifest: DenseManifest = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse '{}'", manifest_path.display()))?;
    if manifest.magic != "HQ8PACK1" {
        bail!("dense manifest magic '{}' != HQ8PACK1", manifest.magic);
    }
    if manifest.count != manifest.entries.len() {
        bail!(
            "dense manifest count {} != {} entries",
            manifest.count,
            manifest.entries.len()
        );
    }
    let file = File::open(dense_path)
        .with_context(|| format!("failed to open '{}'", dense_path.display()))?;
    let file_len = file.metadata()?.len();
    let mut hdr_buf = [0u8; 64];
    file.read_exact_at(&mut hdr_buf, 0)
        .with_context(|| format!("failed to read dense header '{}'", dense_path.display()))?;
    let hdr = parse_dense_header(&hdr_buf)?;
    if hdr.version != 1 {
        bail!("unsupported dense.hq8 version {} (expected 1)", hdr.version);
    }
    if hdr.wht_group != 32 || hdr.block_size != 32 || hdr.codec != 1 {
        bail!(
            "dense.hq8 geometry mismatch: wht_group={} block_size={} codec={} (expected 32/32/1)",
            hdr.wht_group,
            hdr.block_size,
            hdr.codec
        );
    }
    if u64::from(hdr.header_bytes) != manifest.header_bytes
        || hdr.n_entries as usize != manifest.count
    {
        bail!(
            "dense manifest/header mismatch: header_bytes {} vs {}, count {} vs {}",
            hdr.header_bytes,
            manifest.header_bytes,
            hdr.n_entries,
            manifest.count
        );
    }
    if hdr.total_bytes != manifest.bytes || hdr.total_bytes != file_len {
        bail!(
            "dense.hq8 size mismatch: header {} manifest {} file {}",
            hdr.total_bytes,
            manifest.bytes,
            file_len
        );
    }
    if hdr.data_offset != u64::from(hdr.header_bytes)
        || hdr.data_offset.checked_add(hdr.data_bytes) != Some(hdr.total_bytes)
    {
        bail!(
            "dense.hq8 data range mismatch: offset={} data={} total={}",
            hdr.data_offset,
            hdr.data_bytes,
            hdr.total_bytes
        );
    }
    let data_start = hdr.data_offset;
    let data_end = hdr.data_offset + hdr.data_bytes;
    for e in &manifest.entries {
        if e.rows == 0 || e.cols == 0 || !e.cols.is_multiple_of(32) {
            bail!(
                "dense entry '{}' has invalid shape [{}, {}]",
                e.name,
                e.rows,
                e.cols
            );
        }
        let codes = (e.rows as u64)
            .checked_mul(e.cols as u64)
            .ok_or_else(|| anyhow::anyhow!("dense entry '{}' codes size overflow", e.name))?;
        let scales = (e.rows as u64)
            .checked_mul((e.cols / 32) as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("dense entry '{}' scales size overflow", e.name))?;
        if codes != e.codes_bytes || scales != e.scales_bytes {
            bail!(
                "dense entry '{}' byte sizes mismatch: codes {} vs {}, scales {} vs {}",
                e.name,
                e.codes_bytes,
                codes,
                e.scales_bytes,
                scales
            );
        }
        for (label, off, len) in [
            ("codes", e.codes_off, e.codes_bytes),
            ("scales", e.scales_off, e.scales_bytes),
        ] {
            let aligned = off.is_multiple_of(256);
            let in_range =
                off >= data_start && off.checked_add(len).is_some_and(|end| end <= data_end);
            if !aligned || !in_range {
                bail!(
                    "dense entry '{}' {label} range [{off}..+{len}) invalid (aligned={aligned}, in_range={in_range})",
                    e.name
                );
            }
        }
    }
    Ok((manifest, hdr))
}

/// Decodes `rows` rows of `cols` HQ8-32M blocks restricted to column blocks
/// `[block_start..block_start+block_count)` into little-endian IEEE 754 FP16.
/// Output is row-major `[rows, block_count * 32]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_hq8_blocks(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    block_start: usize,
    block_count: usize,
    out: &mut [u8],
) -> Result<()> {
    if cols == 0 || !cols.is_multiple_of(32) {
        bail!("HQ8 decode requires cols divisible by 32, got {cols}");
    }
    let nb = cols / 32;
    if block_start + block_count > nb {
        bail!(
            "HQ8 block range [{block_start}..+{block_count}) exceeds {nb} blocks (cols={cols})"
        );
    }
    if codes.len() != rows * cols {
        bail!(
            "HQ8 codes len {} != expected {} ({rows}x{cols})",
            codes.len(),
            rows * cols
        );
    }
    if scales.len() != rows * nb * 2 {
        bail!(
            "HQ8 scales len {} != expected {} ({rows}x{nb} fp16)",
            scales.len(),
            rows * nb * 2
        );
    }
    let local_cols = block_count * 32;
    if out.len() != rows * local_cols * 2 {
        bail!(
            "HQ8 output len {} != expected {} ({rows}x{local_cols} fp16)",
            out.len(),
            rows * local_cols * 2
        );
    }
    for r in 0..rows {
        let code_row = &codes[r * cols..(r + 1) * cols];
        let scale_row = &scales[r * nb * 2..(r + 1) * nb * 2];
        let out_row = &mut out[r * local_cols * 2..(r + 1) * local_cols * 2];
        for lb in 0..block_count {
            let b = block_start + lb;
            let d = f16_to_f32(u16::from_le_bytes([
                scale_row[b * 2],
                scale_row[b * 2 + 1],
            ]));
            let mut v = [0f32; 32];
            for (j, slot) in v.iter_mut().enumerate() {
                let q = code_row[b * 32 + j] as i8;
                *slot = (q as f32) * d;
            }
            wht32_inplace(&mut v);
            let out_base = lb * 32 * 2;
            for (j, &val) in v.iter().enumerate() {
                let bits = f32_to_f16(val).to_le_bytes();
                out_row[out_base + j * 2] = bits[0];
                out_row[out_base + j * 2 + 1] = bits[1];
            }
        }
    }
    Ok(())
}

/// Decodes full `rows x cols` HQ8-32M blocks into FP16 row-major bytes.
#[cfg(test)]
pub(crate) fn decode_hq8_rows(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [u8],
) -> Result<()> {
    decode_hq8_blocks(codes, scales, rows, cols, 0, cols / 32, out)
}

fn decode_rows_blocks(
    file: &File,
    entry: &DenseEntry,
    row_start: usize,
    row_count: usize,
    block_start: usize,
    block_count: usize,
    workers: usize,
) -> Result<Vec<u8>> {
    let nb = entry.cols / 32;
    let local_cols = block_count * 32;
    let out_row_bytes = local_cols * 2;
    let total_out = row_count
        .checked_mul(out_row_bytes)
        .ok_or_else(|| anyhow::anyhow!("dense entry '{}' output size overflow", entry.name))?;
    let nthreads = if total_out < 1024 * 1024 {
        1
    } else {
        workers.max(1).min(row_count).min(32)
    };
    if nthreads <= 1 {
        let codes_off = entry.codes_off + (row_start as u64) * (entry.cols as u64);
        let scales_off = entry.scales_off + (row_start as u64) * (nb as u64) * 2;
        let mut codes = vec![0u8; row_count * entry.cols];
        let mut scales = vec![0u8; row_count * nb * 2];
        file.read_exact_at(&mut codes, codes_off)
            .with_context(|| format!("dense codes pread failed for '{}'", entry.name))?;
        file.read_exact_at(&mut scales, scales_off)
            .with_context(|| format!("dense scales pread failed for '{}'", entry.name))?;
        let mut out = vec![0u8; total_out];
        decode_hq8_blocks(
            &codes,
            &scales,
            row_count,
            entry.cols,
            block_start,
            block_count,
            &mut out,
        )?;
        return Ok(out);
    }
    let rows_per = row_count.div_ceil(nthreads);
    let parts: Vec<Vec<u8>> = std::thread::scope(|scope| -> Result<Vec<Vec<u8>>> {
        let mut handles = Vec::with_capacity(nthreads);
        let mut start = 0usize;
        while start < row_count {
            let end = (start + rows_per).min(row_count);
            let count = end - start;
            let abs_start = row_start + start;
            handles.push(scope.spawn(move || -> Result<Vec<u8>> {
                let codes_off = entry.codes_off + (abs_start as u64) * (entry.cols as u64);
                let scales_off = entry.scales_off + (abs_start as u64) * (nb as u64) * 2;
                let mut codes = vec![0u8; count * entry.cols];
                let mut scales = vec![0u8; count * nb * 2];
                file.read_exact_at(&mut codes, codes_off)
                    .with_context(|| format!("dense codes pread failed for '{}'", entry.name))?;
                file.read_exact_at(&mut scales, scales_off)
                    .with_context(|| format!("dense scales pread failed for '{}'", entry.name))?;
                let mut out = vec![0u8; count * out_row_bytes];
                decode_hq8_blocks(
                    &codes,
                    &scales,
                    count,
                    entry.cols,
                    block_start,
                    block_count,
                    &mut out,
                )?;
                Ok(out)
            }));
            start = end;
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("dense HQ8 worker thread panicked"))??,
            );
        }
        Ok(out)
    })?;
    let mut out = Vec::with_capacity(total_out);
    for part in parts {
        out.extend_from_slice(&part);
    }
    Ok(out)
}

/// How a dense projection is partitioned for TP (matching the runner's weight binding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseShard {
    /// Full tensor on every rank (replicated prefix).
    Replicated,
    /// Split output rows N across ranks: local shape `[N/tp, K]`.
    ColParallel,
    /// Split input columns K across ranks: local shape `[N, K/tp]`.
    RowParallel,
}

pub(crate) fn classify_dense_name(name: &str) -> DenseShard {
    let Some(rest) = name.strip_prefix("model.layers.") else {
        return DenseShard::Replicated;
    };
    let Some((layer, tail)) = rest.split_once('.') else {
        return DenseShard::Replicated;
    };
    match tail {
        "self_attn.q_b_proj.weight"
        | "self_attn.kv_b_proj.weight"
        | "self_attn.linear_gate.weight" => DenseShard::ColParallel,
        "self_attn.o_proj.weight" => DenseShard::RowParallel,
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" if layer == "0" => DenseShard::ColParallel,
        "mlp.down_proj.weight" if layer == "0" => DenseShard::RowParallel,
        "mlp.shared_experts.gate_proj.weight" | "mlp.shared_experts.up_proj.weight" => {
            DenseShard::ColParallel
        }
        "mlp.shared_experts.down_proj.weight" => DenseShard::RowParallel,
        _ => DenseShard::Replicated,
    }
}

/// Emits all replicated `dense.hq8` entries (unchanged full shape) during the replicated phase.
pub(crate) fn emit_dense_replicated(
    writers: &mut [OnecwWriter],
    dense_path: &Path,
    manifest_path: &Path,
    mode: Hy41DenseMode,
    workers: usize,
) -> Result<usize> {
    if mode == Hy41DenseMode::Hq8 {
        return emit_hq8_replicated(writers, dense_path, manifest_path);
    }
    let (manifest, _hdr) = load_dense_manifest(dense_path, manifest_path)?;
    let file = File::open(dense_path)
        .with_context(|| format!("failed to open '{}'", dense_path.display()))?;
    let mut emitted = 0usize;
    for entry in &manifest.entries {
        if classify_dense_name(&entry.name) != DenseShard::Replicated {
            continue;
        }
        let nb = entry.cols / 32;
        let bytes = decode_rows_blocks(&file, entry, 0, entry.rows, 0, nb, workers)?;
        let shape = vec![entry.rows as i64, entry.cols as i64];
        let nbytes = bytes.len() as u64;
        for w in writers.iter_mut() {
            let data = if w.omits_replicated_bytes() {
                None
            } else {
                Some(bytes.as_slice())
            };
            w.add_tensor(
                entry.name.clone(),
                data,
                "fp16",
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

/// Emits column-parallel and row-parallel `dense.hq8` entries as per-rank FP16 shards
/// (original HF names, local shapes) during the sharded phase.
pub(crate) fn emit_dense_sharded(
    writers: &mut [OnecwWriter],
    dense_path: &Path,
    manifest_path: &Path,
    mode: Hy41DenseMode,
    tp: usize,
    workers: usize,
) -> Result<usize> {
    if mode == Hy41DenseMode::Hq8 {
        return emit_hq8_sharded(writers, dense_path, manifest_path, tp);
    }
    let (manifest, _hdr) = load_dense_manifest(dense_path, manifest_path)?;
    let file = File::open(dense_path)
        .with_context(|| format!("failed to open '{}'", dense_path.display()))?;
    let mut emitted = 0usize;
    for entry in &manifest.entries {
        let mode = classify_dense_name(&entry.name);
        if mode == DenseShard::Replicated {
            continue;
        }
        let nb = entry.cols / 32;
        emitted += 1;
        match mode {
            DenseShard::ColParallel => {
                if !entry.rows.is_multiple_of(tp) {
                    bail!(
                        "column-parallel tensor '{}' rows={} not divisible by tp={tp}",
                        entry.name,
                        entry.rows
                    );
                }
                let rows_local = entry.rows / tp;
                let shape = vec![rows_local as i64, entry.cols as i64];
                for (rank, w) in writers.iter_mut().enumerate() {
                    let bytes = decode_rows_blocks(
                        &file,
                        entry,
                        rank * rows_local,
                        rows_local,
                        0,
                        nb,
                        workers,
                    )?;
                    let nbytes = bytes.len() as u64;
                    w.add_tensor(
                        entry.name.clone(),
                        Some(&bytes),
                        "fp16",
                        "row_major",
                        shape.clone(),
                        nbytes,
                        false,
                        1.0,
                        false,
                    )?;
                }
            }
            DenseShard::RowParallel => {
                if !nb.is_multiple_of(tp) {
                    bail!(
                        "row-parallel tensor '{}' columns={} blocks={} not divisible by tp={tp}",
                        entry.name,
                        entry.cols,
                        nb
                    );
                }
                let blocks_local = nb / tp;
                let cols_local = blocks_local * 32;
                let shape = vec![entry.rows as i64, cols_local as i64];
                for (rank, w) in writers.iter_mut().enumerate() {
                    let bytes = decode_rows_blocks(
                        &file,
                        entry,
                        0,
                        entry.rows,
                        rank * blocks_local,
                        blocks_local,
                        workers,
                    )?;
                    let nbytes = bytes.len() as u64;
                    w.add_tensor(
                        entry.name.clone(),
                        Some(&bytes),
                        "fp16",
                        "row_major",
                        shape.clone(),
                        nbytes,
                        false,
                        1.0,
                        false,
                    )?;
                }
            }
            DenseShard::Replicated => {}
        }
    }
    Ok(emitted)
}
