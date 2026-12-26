// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash hybrid packer: native HQ8-32M dense shard emission
// (INT8 codes + separate FP16 per-32-block scales, WHT-32 layout, TP4 sharding).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::onecw_writer::OnecwWriter;

use super::dense::{DenseEntry, DenseShard, classify_dense_name, load_dense_manifest};

/// How dense HQ8-32M projections are stored in the `.1cw` shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Hy41DenseMode {
    /// Native HQ8-32M: INT8 codes (`dtype = "hq8"`, `layout = "hq8_wht32"`) under the original
    /// HF weight name plus a separate FP16 per-32-block scale tensor `<prefix>.hq8_scales`
    /// shaped `[n_local, k_local / 32]`. No dequantization happens at pack time.
    #[default]
    Hq8,
    /// M1 fallback: inverse-WHT-32 dequantized FP16 under the original HF weight name.
    F16,
}

impl Hy41DenseMode {
    /// Mode name recorded in `pack_meta.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hq8 => "hq8",
            Self::F16 => "f16",
        }
    }
}

/// Suffix of the separate FP16 per-32-block scale tensor (`<prefix>.hq8_scales`).
pub const HQ8_SCALES_SUFFIX: &str = ".hq8_scales";

/// Scale tensor name for a dense weight name:
/// `model.layers.0.self_attn.q_b_proj.weight` -> `model.layers.0.self_attn.q_b_proj.hq8_scales`.
pub fn hq8_scales_name(weight_name: &str) -> String {
    let base = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    format!("{base}{HQ8_SCALES_SUFFIX}")
}

fn pread_dense_bytes(file: &File, off: u64, len: usize, what: &str) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    file.read_exact_at(&mut buf, off)
        .with_context(|| format!("dense {what} pread failed at offset {off}"))?;
    Ok(buf)
}

/// Reads rows `[row_start, row_start + row_count)` of an HQ8 entry as contiguous row-major
/// codes `[row_count, cols]` and scales `[row_count, cols / 32]` (little-endian FP16).
fn read_hq8_rows(
    file: &File,
    entry: &DenseEntry,
    row_start: usize,
    row_count: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let nb = entry.cols / 32;
    let codes_off = entry.codes_off + (row_start as u64) * (entry.cols as u64);
    let scales_off = entry.scales_off + (row_start as u64) * (nb as u64) * 2;
    let codes = pread_dense_bytes(file, codes_off, row_count * entry.cols, "codes")?;
    let scales = pread_dense_bytes(file, scales_off, row_count * nb * 2, "scales")?;
    Ok((codes, scales))
}

/// Slices 32-column blocks `[block_start, block_start + block_count)` out of full row-major
/// HQ8 payloads: returns `[rows, block_count * 32]` codes and `[rows, block_count]` scales.
pub(crate) fn slice_hq8_blocks(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    block_start: usize,
    block_count: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let nb = cols / 32;
    if block_start + block_count > nb {
        bail!("HQ8 block slice [{block_start}..+{block_count}) exceeds {nb} blocks (cols={cols})");
    }
    let local_cols = block_count * 32;
    if codes.len() != rows * cols || scales.len() != rows * nb * 2 {
        bail!(
            "HQ8 payload size mismatch: codes {} (want {}), scales {} (want {})",
            codes.len(),
            rows * cols,
            scales.len(),
            rows * nb * 2
        );
    }
    let mut out_codes = vec![0u8; rows * local_cols];
    let mut out_scales = vec![0u8; rows * block_count * 2];
    let c_off = block_start * 32;
    let s_off = block_start * 2;
    for r in 0..rows {
        let c_src = &codes[r * cols + c_off..r * cols + c_off + local_cols];
        out_codes[r * local_cols..(r + 1) * local_cols].copy_from_slice(c_src);
        let s_src = &scales[r * nb * 2 + s_off..r * nb * 2 + s_off + block_count * 2];
        out_scales[r * block_count * 2..(r + 1) * block_count * 2].copy_from_slice(s_src);
    }
    Ok((out_codes, out_scales))
}

/// Emits one native HQ8 dense tensor pair (codes + separate FP16 scales) into a rank writer.
fn add_hq8_pair(
    w: &mut OnecwWriter,
    name: &str,
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    replicated: bool,
) -> Result<()> {
    if cols == 0 || !cols.is_multiple_of(32) {
        bail!("HQ8 dense tensor '{name}' columns={cols} not divisible by 32");
    }
    if codes.len() != rows * cols || scales.len() != rows * (cols / 32) * 2 {
        bail!(
            "HQ8 dense tensor '{name}' payload mismatch: codes {} (want {}), scales {} (want {})",
            codes.len(),
            rows * cols,
            scales.len(),
            rows * (cols / 32) * 2
        );
    }
    w.add_tensor(
        name.to_string(),
        Some(codes),
        "hq8",
        "hq8_wht32",
        vec![rows as i64, cols as i64],
        codes.len() as u64,
        replicated,
        1.0,
        false,
    )?;
    w.add_tensor(
        hq8_scales_name(name),
        Some(scales),
        "fp16",
        "row_major",
        vec![rows as i64, (cols / 32) as i64],
        scales.len() as u64,
        replicated,
        1.0,
        false,
    )?;
    Ok(())
}

pub(crate) fn emit_hq8_replicated(
    writers: &mut [OnecwWriter],
    dense_path: &Path,
    manifest_path: &Path,
) -> Result<usize> {
    let (manifest, _hdr) = load_dense_manifest(dense_path, manifest_path)?;
    let file = File::open(dense_path)
        .with_context(|| format!("failed to open '{}'", dense_path.display()))?;
    let mut emitted = 0usize;
    for entry in &manifest.entries {
        if classify_dense_name(&entry.name) != DenseShard::Replicated {
            continue;
        }
        let (codes, scales) = read_hq8_rows(&file, entry, 0, entry.rows)?;
        for w in writers.iter_mut() {
            add_hq8_pair(
                w,
                &entry.name,
                &codes,
                &scales,
                entry.rows,
                entry.cols,
                true,
            )?;
        }
        emitted += 1;
    }
    Ok(emitted)
}

pub(crate) fn emit_hq8_sharded(
    writers: &mut [OnecwWriter],
    dense_path: &Path,
    manifest_path: &Path,
    tp: usize,
) -> Result<usize> {
    let (manifest, _hdr) = load_dense_manifest(dense_path, manifest_path)?;
    let file = File::open(dense_path)
        .with_context(|| format!("failed to open '{}'", dense_path.display()))?;
    let mut emitted = 0usize;
    for entry in &manifest.entries {
        let mode = classify_dense_name(&entry.name);
        if mode == DenseShard::Replicated {
            continue;
        }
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
                for (rank, w) in writers.iter_mut().enumerate() {
                    let (codes, scales) =
                        read_hq8_rows(&file, entry, rank * rows_local, rows_local)?;
                    add_hq8_pair(
                        w,
                        &entry.name,
                        &codes,
                        &scales,
                        rows_local,
                        entry.cols,
                        false,
                    )?;
                }
            }
            DenseShard::RowParallel => {
                let nb = entry.cols / 32;
                if !nb.is_multiple_of(tp) {
                    bail!(
                        "row-parallel tensor '{}' columns={} blocks={} not divisible by tp={tp}",
                        entry.name,
                        entry.cols,
                        nb
                    );
                }
                let blocks_local = nb / tp;
                let (codes, scales) = read_hq8_rows(&file, entry, 0, entry.rows)?;
                for (rank, w) in writers.iter_mut().enumerate() {
                    let (c_slice, s_slice) = slice_hq8_blocks(
                        &codes,
                        &scales,
                        entry.rows,
                        entry.cols,
                        rank * blocks_local,
                        blocks_local,
                    )?;
                    add_hq8_pair(
                        w,
                        &entry.name,
                        &c_slice,
                        &s_slice,
                        entry.rows,
                        blocks_local * 32,
                        false,
                    )?;
                }
            }
            DenseShard::Replicated => {}
        }
    }
    Ok(emitted)
}
