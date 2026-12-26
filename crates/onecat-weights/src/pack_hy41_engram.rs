// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Hy4.1-flash hybrid packer: host-side Engram metadata sidecar
// (`hy41_engram_meta.json`). The 66 GB `engram.int8.bin` table is never copied.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::pack_hy41::Hy41Spec;
use crate::st_reader::RawSafetensorsStore;

/// NumPy `default_rng(0 + 10007 * lid1).integers(0, bound, size=3) * 2 + 1` for the
/// Hy4.1-flash module layers `[1, 11, 21, 31]` (1-based config ids `[2, 12, 22, 32]`),
/// already frozen in the official/reference Engram manifest. Each layer contributes three
/// odd uint64 hash multipliers `[m0, m1, m2]`.
pub(crate) const HY41_ENGRAM_MULTIPLIERS: [u64; 12] = [
    81853575799317,
    39690085502883,
    24229915018165,
    19457948045719,
    44729556510419,
    84779352922315,
    72974230057307,
    21530602121221,
    55998057243097,
    29128509562787,
    16745155128523,
    22474588302733,
];

fn parse_lookup_table_i32(store: &RawSafetensorsStore, key: &str) -> Result<Vec<i64>> {
    let meta = store
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing Engram lookup table '{key}'"))?;
    if meta.dtype != crate::st_reader::RawStDtype::I32 {
        bail!(
            "Engram lookup table '{key}' has dtype {:?}, expected I32",
            meta.dtype
        );
    }
    let raw = store
        .read_tensor(key)
        .with_context(|| format!("failed to read '{key}'"))?;
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(*c) as i64);
    }
    if out.iter().any(|&v| v < 0) {
        bail!("Engram lookup table '{key}' contains negative compressed ids");
    }
    Ok(out)
}

/// Builds the `hy41_engram_meta.json` payload for the pack directory.
pub(crate) fn build_engram_meta(
    model_dir: &Path,
    spec: &Hy41Spec,
    engram_path: &Path,
    engram_manifest_path: &Path,
    rest_path: &Path,
) -> Result<Value> {
    if spec.engram_layers_1based.is_empty() {
        bail!("config.json has no engram_layer_ids; cannot build hy41_engram_meta.json");
    }
    let layers_0based: Vec<usize> = spec.engram_layers_1based.iter().map(|&l| l - 1).collect();
    let expected_layers: [usize; 4] = [2, 12, 22, 32];
    if spec.engram_layers_1based.as_slice() != expected_layers || spec.engram_seed != 0 {
        bail!(
            "unsupported Engram config: layers={:?} seed={} (packer has frozen hash multipliers only for layers [2,12,22,32], seed 0)",
            spec.engram_layers_1based,
            spec.engram_seed
        );
    }
    let n_cols = (spec.engram_ngram - 1) * spec.engram_n_head;
    if n_cols != 16 || spec.engram_n_embed / spec.engram_n_head != 96 {
        bail!(
            "unsupported Engram geometry: ngram={} heads_per_ngram={} n_embed={} (expected 3/8/768)",
            spec.engram_ngram,
            spec.engram_n_head,
            spec.engram_n_embed
        );
    }

    let raw_manifest = fs::read_to_string(engram_manifest_path)
        .with_context(|| format!("failed to read '{}'", engram_manifest_path.display()))?;
    let manifest: Value = serde_json::from_str(&raw_manifest)
        .with_context(|| format!("failed to parse '{}'", engram_manifest_path.display()))?;
    let row_bytes = manifest
        .get("row_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("engram manifest missing row_bytes"))? as usize;
    let row_dim = manifest
        .get("row_dim")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("engram manifest missing row_dim"))? as usize;
    if row_bytes != 100 || row_dim != 96 {
        bail!("unsupported Engram row format: row_bytes={row_bytes} row_dim={row_dim} (expected 100/96)");
    }
    let total_rows = manifest
        .get("rows")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("engram manifest missing rows"))?;
    let manifest_bytes = manifest.get("bytes").and_then(Value::as_u64);
    let file_len = fs::metadata(engram_path)
        .with_context(|| format!("failed to stat '{}'", engram_path.display()))?
        .len();
    let expected_bytes = total_rows
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| anyhow::anyhow!("Engram byte size overflow"))?;
    if file_len != expected_bytes {
        bail!(
            "engram.int8.bin size {file_len} != expected {expected_bytes} ({total_rows} rows x {row_bytes} B)"
        );
    }
    if let Some(mb) = manifest_bytes
        && mb != expected_bytes
    {
        bail!("engram manifest bytes {mb} != expected {expected_bytes}");
    }

    // Primes and global row offsets per module/head, derived from config.
    let mut primes: Vec<Vec<u64>> = Vec::with_capacity(layers_0based.len());
    let mut offsets: Vec<Vec<u64>> = Vec::with_capacity(layers_0based.len());
    let mut module_row_counts: Vec<u64> = Vec::with_capacity(layers_0based.len());
    let mut base_row: u64 = 0;
    for &lid1 in &spec.engram_layers_1based {
        let groups = spec
            .engram_primes_raw
            .get(&lid1.to_string())
            .and_then(Value::as_array)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "config.json engram_layer_head_vocab_sizes missing layer '{lid1}'"
                )
            })?;
        let mut flat = Vec::with_capacity(n_cols);
        for g in groups {
            let arr = g
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("invalid prime group for Engram layer {lid1}"))?;
            for p in arr {
                let p = p
                    .as_u64()
                    .filter(|&p| p > 0)
                    .ok_or_else(|| anyhow::anyhow!("invalid prime in Engram layer {lid1}"))?;
                flat.push(p);
            }
        }
        if flat.len() != n_cols {
            bail!(
                "Engram layer {lid1} has {} primes, expected {n_cols}",
                flat.len()
            );
        }
        let mut offs = Vec::with_capacity(n_cols);
        for &p in &flat {
            offs.push(base_row);
            base_row = base_row
                .checked_add(p)
                .ok_or_else(|| anyhow::anyhow!("Engram row offset overflow"))?;
        }
        module_row_counts.push(flat.iter().sum());
        primes.push(flat);
        offsets.push(offs);
    }
    if base_row != total_rows {
        bail!(
            "Engram prime row sum {base_row} != engram manifest rows {total_rows}"
        );
    }

    // Validate module order / table offsets from engram_quantized.json.
    let tables_val = manifest
        .get("tables")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("engram manifest missing tables"))?;
    if tables_val.len() != layers_0based.len() {
        bail!(
            "engram manifest lists {} tables, expected {}",
            tables_val.len(),
            layers_0based.len()
        );
    }
    let mut tables = Vec::with_capacity(tables_val.len());
    let mut cum_rows: u64 = 0;
    for (i, t) in tables_val.iter().enumerate() {
        let layer = t
            .get("layer")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| anyhow::anyhow!("engram table {i} missing layer"))?;
        if layer != layers_0based[i] {
            bail!(
                "engram table {i} layer {layer} != expected {}",
                layers_0based[i]
            );
        }
        let rows = t
            .get("rows")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("engram table {i} missing rows"))?;
        if rows != module_row_counts[i] {
            bail!(
                "engram table {i} rows {rows} != config prime sum {}",
                module_row_counts[i]
            );
        }
        let expected_off = cum_rows * row_bytes as u64;
        let dst_off = t
            .get("dst_off")
            .and_then(Value::as_u64)
            .unwrap_or(expected_off);
        if dst_off != expected_off {
            bail!(
                "engram table {i} dst_off {dst_off} != cumulative rows offset {expected_off}"
            );
        }
        tables.push(json!({
            "module": i,
            "layer": layer,
            "rows": rows,
            "row_start": cum_rows,
            "byte_off": dst_off,
        }));
        cum_rows += rows;
    }
    if cum_rows != total_rows {
        bail!("engram tables row sum {cum_rows} != total_rows {total_rows}");
    }

    // Token map: lookup_table I32 from rest.safetensors (all Engram layers must agree),
    // extended with identity beyond the compressed table length.
    let store = RawSafetensorsStore::open(rest_path)
        .with_context(|| format!("failed to open '{}'", rest_path.display()))?;
    let mut token_map: Option<Vec<i64>> = None;
    for &layer0 in &layers_0based {
        let key = format!("model.layers.{layer0}.engram_layer.lookup_table");
        if !store.meta(&key).is_some() {
            continue;
        }
        let table = parse_lookup_table_i32(&store, &key)?;
        match &token_map {
            Some(prev) if prev != &table => {
                bail!("Engram lookup_table tensors differ across layers (mismatch at '{key}')");
            }
            Some(_) => {}
            None => token_map = Some(table),
        }
    }
    let mut token_map = token_map.ok_or_else(|| {
        anyhow::anyhow!("no engram_layer.lookup_table I32 tensor found in rest.safetensors")
    })?;
    let compressed_vocab_size = token_map
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let lookup_table_size = token_map.len();
    if token_map.len() < spec.vocab_size {
        let start = token_map.len() as i64;
        token_map.extend(start..spec.vocab_size as i64);
    } else if token_map.len() > spec.vocab_size {
        token_map.truncate(spec.vocab_size);
    }
    let pad_id = spec.engram_pad_id as usize;
    if pad_id >= token_map.len() {
        bail!(
            "engram_pad_id {pad_id} out of range for token_map len {}",
            token_map.len()
        );
    }
    let pad_compressed_id = token_map[pad_id];
    // Tokens beyond the shipped lookup table (e.g. the image/video special ids
    // 120118..120124 and the padded tail 120818..120831) must hash through the compressed pad
    // id (`lookup_table[pad_id]`), matching vLLM's padded `token_map` / transformers
    // `hash_ngrams` `where(ids < table_size, lookup_table[clamp(ids)], lookup_table[pad_id])`.
    if token_map.len() > lookup_table_size {
        for v in &mut token_map[lookup_table_size..] {
            *v = pad_compressed_id;
        }
    }

    let file_abs = fs::canonicalize(engram_path).unwrap_or_else(|_| engram_path.to_path_buf());
    let engram_basename = engram_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("engram.int8.bin");

    Ok(json!({
        "format": "hy41-engram-meta-v1",
        "model_type": "hy_v4_flash",
        "row_bytes": row_bytes,
        "row_dim": row_dim,
        "rows": total_rows,
        "bytes": expected_bytes,
        "file": file_abs.display().to_string(),
        "engram_file_basename": engram_basename,
        "relative_path": spec.engram_file,
        "source_model": model_dir.display().to_string(),
        "layers_0based": layers_0based,
        "layers_1based": spec.engram_layers_1based,
        "ngram_size": spec.engram_ngram,
        "heads_per_ngram": spec.engram_n_head,
        "n_cols": n_cols,
        "head_dim": 96,
        "pad_id": spec.engram_pad_id,
        "pad_compressed_id": pad_compressed_id,
        "lookup_table_size": lookup_table_size,
        "image_token_id": spec.image_token_id,
        "video_token_id": spec.video_token_id,
        "seed": spec.engram_seed,
        "compressed_vocab_size": compressed_vocab_size,
        "vocab_size": spec.vocab_size,
        "multipliers": HY41_ENGRAM_MULTIPLIERS,
        "primes": primes,
        "offsets": offsets,
        "module_row_counts": module_row_counts,
        "tables": tables,
        "token_map": token_map,
    }))
}
