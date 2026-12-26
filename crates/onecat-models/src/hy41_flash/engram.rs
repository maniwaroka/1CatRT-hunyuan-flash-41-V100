// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash Engram host table reader, exact token hash and 100-byte row gather.
//
// Rows live in the read-only `hybrid/engram.int8.bin` sidecar (66 GB) and are never copied into
// `.1cw` or VRAM. Metadata (`hy41_engram_meta.json`, written by the packer) records the table
// layout, NumPy-PCG64 layer multipliers, per-head primes/offsets and the compressed token map.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::types::{HY41_ENGRAM_HEADS, HY41_ENGRAM_ROW_BYTES, HY41_ENGRAM_ROW_DIM};

const ENGRAM_META_FILE: &str = "hy41_engram_meta.json";

fn flatten_u64(v: &Value, out: &mut Vec<u64>) {
    match v {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                out.push(u);
            }
        }
        Value::Array(a) => {
            for x in a {
                flatten_u64(x, out);
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone)]
pub struct EngramTableMeta {
    pub rows: u64,
    /// Byte offset of row 0 of this table inside `engram.int8.bin`.
    pub byte_off: u64,
    /// Global row id of row 0 of this table.
    pub base_row: u64,
}

/// Resolved Hy4.1 Engram metadata shared by all four Engram layers.
#[derive(Debug, Clone)]
pub struct EngramMeta {
    pub layers_0based: Vec<usize>,
    pub row_bytes: usize,
    pub pad_compressed_id: i32,
    /// Token id of the Engram pad token (`engram_pad_id` / `ple_pad_id`, 120002).
    pub pad_id: i32,
    /// Size of the shipped compressed lookup table (120818). Token ids at or above this map
    /// to the compressed pad id in n-gram history (`hash_ngrams` reference rule).
    pub lookup_table_size: usize,
    /// Vision placeholder token ids that never contribute an Engram n-gram row
    /// (Hy4.1 `build_ple_inputs`: image pad 120120 and video pad 120124).
    pub image_token_id: i32,
    pub video_token_id: i32,
    /// `[module][ngram]` odd PCG64 multipliers (4 x 3).
    pub multipliers: Vec<u64>,
    /// `[module][head]` primes (4 x 16).
    pub primes: Vec<u64>,
    /// `[module][head]` global row offsets (4 x 16).
    pub offsets: Vec<u64>,
    pub tables: Vec<EngramTableMeta>,
    /// Compressed-vocab id per token id (`len == vocab_size`).
    pub token_map: Vec<i32>,
    pub file: PathBuf,
}

impl EngramMeta {
    pub fn load(pack_dir: &Path, model_dir: Option<&Path>) -> Result<Self> {
        let path = pack_dir.join(ENGRAM_META_FILE);
        let bytes = std::fs::read(&path).with_context(|| {
            format!(
                "missing Hy4.1 Engram metadata '{}' (packer must write it next to the .1cw files)",
                path.display()
            )
        })?;
        let root: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("invalid Engram metadata JSON '{}'", path.display()))?;
        let layers_0based: Vec<usize> = root
            .get("layers_0based")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        if layers_0based != vec![1, 11, 21, 31] {
            bail!("unexpected Engram layers {layers_0based:?} (expected [1, 11, 21, 31])");
        }
        let row_bytes = root
            .get("row_bytes")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(HY41_ENGRAM_ROW_BYTES);
        let row_dim = root
            .get("row_dim")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(HY41_ENGRAM_ROW_DIM);
        if row_bytes != HY41_ENGRAM_ROW_BYTES || row_dim != HY41_ENGRAM_ROW_DIM {
            bail!("unsupported Engram row layout {row_bytes}/{row_dim} (expected 100/96)");
        }
        let mut multipliers = Vec::new();
        if let Some(v) = root.get("multipliers") {
            flatten_u64(v, &mut multipliers);
        }
        let mut primes = Vec::new();
        if let Some(v) = root.get("primes") {
            flatten_u64(v, &mut primes);
        }
        let mut offsets = Vec::new();
        if let Some(v) = root.get("offsets") {
            flatten_u64(v, &mut offsets);
        }
        let modules = layers_0based.len();
        if multipliers.len() != modules * 3
            || primes.len() != modules * HY41_ENGRAM_HEADS
            || offsets.len() != modules * HY41_ENGRAM_HEADS
        {
            bail!(
                "Engram metadata shape mismatch: mult={} primes={} offsets={} (modules={modules})",
                multipliers.len(),
                primes.len(),
                offsets.len()
            );
        }
        let raw_tables = root
            .get("tables")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("Engram metadata missing 'tables'"))?;
        if raw_tables.len() != modules {
            bail!("Engram metadata tables len {} != modules {modules}", raw_tables.len());
        }
        let mut tables = Vec::with_capacity(modules);
        for m in 0..modules {
            let t = &raw_tables[m];
            let byte_off = t
                .get("byte_off")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow::anyhow!("Engram table {m} missing byte_off"))?;
            let rows = t
                .get("rows")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow::anyhow!("Engram table {m} missing rows"))?;
            let base_row = offsets[m * HY41_ENGRAM_HEADS];
            if byte_off != base_row * row_bytes as u64 {
                bail!(
                    "Engram table {m} byte_off {byte_off} inconsistent with base row {base_row} * {row_bytes}"
                );
            }
            tables.push(EngramTableMeta {
                rows,
                byte_off,
                base_row,
            });
        }
        let token_map: Vec<i32> = root
            .get("token_map")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|x| x.as_i64().unwrap_or(-1) as i32)
                    .collect()
            })
            .unwrap_or_default();
        let token_map = if token_map.is_empty() {
            bail!("Engram metadata missing token_map (compressed token ids)");
        } else {
            token_map
        };
        // Resolve the sidecar path: pack-dir relative or absolute, then model-dir fallback.
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(f) = root.get("file").and_then(Value::as_str) {
            let p = PathBuf::from(f);
            if p.is_absolute() {
                candidates.push(p);
            } else {
                candidates.push(pack_dir.join(&p));
            }
        }
        if let Some(b) = root.get("engram_file_basename").and_then(Value::as_str) {
            candidates.push(pack_dir.join(b));
        }
        candidates.push(pack_dir.join("engram.int8.bin"));
        if let Some(md) = model_dir {
            candidates.push(md.join("engram.int8.bin"));
        }
        let file = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Engram sidecar engram.int8.bin not found (searched pack dir '{}' and model dir)",
                    pack_dir.display()
                )
            })?;
        Ok(Self {
            layers_0based,
            row_bytes,
            pad_compressed_id: root
                .get("pad_compressed_id")
                .and_then(Value::as_i64)
                .unwrap_or(91_804) as i32,
            pad_id: root
                .get("pad_id")
                .and_then(Value::as_i64)
                .unwrap_or(120_002) as i32,
            lookup_table_size: root
                .get("lookup_table_size")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(120_818),
            image_token_id: root
                .get("image_token_id")
                .and_then(Value::as_i64)
                .unwrap_or(120_120) as i32,
            video_token_id: root
                .get("video_token_id")
                .and_then(Value::as_i64)
                .unwrap_or(120_124) as i32,
            multipliers,
            primes,
            offsets,
            tables,
            token_map,
            file,
        })
    }

    /// Exact reference `EngramTableReader.hash_tokens` for one module.
    /// Returns `(global_row_ids [T*16], valid [T*16] f32)`.
    pub fn hash_rows(&self, module: usize, token_ids: &[i32]) -> (Vec<u64>, Vec<f32>) {
        let t = token_ids.len();
        let n_head = HY41_ENGRAM_HEADS / 2;
        let mult = &self.multipliers[module * 3..module * 3 + 3];
        let primes = &self.primes[module * HY41_ENGRAM_HEADS..(module + 1) * HY41_ENGRAM_HEADS];
        let offs = &self.offsets[module * HY41_ENGRAM_HEADS..(module + 1) * HY41_ENGRAM_HEADS];
        let pad = self.pad_compressed_id as i64;
        let vocab = self.token_map.len() as i64;
        let table = (self.lookup_table_size as i64).clamp(0, vocab);
        let mut cids = vec![-1i64; t];
        for (i, &tok) in token_ids.iter().enumerate() {
            let id = tok as i64;
            if id >= 0 && id < vocab {
                // Reference `hash_ngrams`: ids below the shipped lookup table use its map;
                // ids at/above the table size hash as the compressed pad id.
                cids[i] = if id < table {
                    self.token_map[id as usize] as i64
                } else {
                    pad
                };
            }
        }
        let mut rows = vec![0u64; t * HY41_ENGRAM_HEADS];
        let mut valid = vec![0f32; t * HY41_ENGRAM_HEADS];
        for i in 0..t {
            let dead = cids[i] < 0;
            let own = token_ids[i];
            // `build_ple_inputs` / vLLM `skip_ids`: pad and image/video placeholder tokens
            // never contribute an Engram row (but still hash as history for later tokens).
            let skip = own < 0
                || own as i64 >= vocab
                || own == self.pad_id
                || own == self.image_token_id
                || own == self.video_token_id;
            let c0 = if dead { pad } else { cids[i] } as u64;
            let c1 = if i == 0 || cids[i - 1] < 0 { pad } else { cids[i - 1] } as u64;
            let c2 = if i < 2 || cids[i - 2] < 0 { pad } else { cids[i - 2] } as u64;
            let r1 = (c0.wrapping_mul(mult[0])) ^ (c1.wrapping_mul(mult[1]));
            let r2 = r1 ^ (c2.wrapping_mul(mult[2]));
            for h in 0..n_head {
                rows[i * HY41_ENGRAM_HEADS + h] = r1 % primes[h] + offs[h];
                rows[i * HY41_ENGRAM_HEADS + n_head + h] = r2 % primes[n_head + h] + offs[n_head + h];
            }
            if !dead && !skip {
                for h in 0..HY41_ENGRAM_HEADS {
                    valid[i * HY41_ENGRAM_HEADS + h] = 1.0;
                }
            }
        }
        (rows, valid)
    }
}

/// Initial rolling 3-token Engram history `[t-3, t-2, t-1]` for a chunk/step whose first
/// token has logical position `start_pos`.
///
/// Reference semantics: a step starting at position 0 has no prior tokens; a continuation
/// (chunked prefill or decode) uses the runner's stored per-slot history, unless the engine
/// supplied an explicit prefix-cache seed (the runner clears the slot in that case). The same
/// history applies to **every** Engram layer of the forward: the 3-gram hash depends only on
/// the token stream, never on the layer index.
pub fn initial_engram_history(
    start_pos: i32,
    stored: [i32; 3],
    seed: Option<[i32; 3]>,
) -> [i32; 3] {
    if start_pos <= 0 {
        [-1, -1, -1]
    } else if stored != [-1, -1, -1] {
        stored
    } else if let Some(seed) = seed {
        seed
    } else {
        [-1, -1, -1]
    }
}

/// Advances `[t-3, t-2, t-1]` over `tokens` in order and returns the history after the last
/// token (committed once per forward so the next chunk/decode step continues the stream).
pub fn advance_engram_history(mut hist: [i32; 3], tokens: &[i32]) -> [i32; 3] {
    for &tok in tokens {
        hist = [hist[1], hist[2], tok];
    }
    hist
}

/// Host-side Engram table reader (safe `pread` of 100-byte rows; no mmap / no unsafe).
pub struct EngramHost {
    pub meta: EngramMeta,
    file: File,
}

impl EngramHost {
    pub fn open(pack_dir: &Path, model_dir: Option<&Path>) -> Result<Self> {
        let meta = EngramMeta::load(pack_dir, model_dir)?;
        let file = File::open(&meta.file)
            .with_context(|| format!("opening Engram sidecar '{}'", meta.file.display()))?;
        let file_len = file.metadata()?.len();
        let last = meta
            .tables
            .last()
            .map(|t| t.byte_off + t.rows * meta.row_bytes as u64)
            .unwrap_or(0);
        if file_len < last {
            bail!(
                "Engram sidecar '{}' is {file_len} bytes, metadata requires at least {last}",
                meta.file.display()
            );
        }
        Ok(Self { meta, file })
    }

    /// Gathers raw packed rows for global row ids `rows`, parallelised across host threads
    /// (`read_at` on disjoint row slices; page-cache warm reads are syscall/CPU bound).
    pub fn gather_rows(
        &self,
        module: usize,
        rows: &[u64],
        valid: Vec<f32>,
    ) -> Result<(Vec<u8>, Vec<f32>)> {
        let rb = self.meta.row_bytes;
        let table = self
            .meta
            .tables
            .get(module)
            .ok_or_else(|| anyhow::anyhow!("Engram module {module} out of range"))?;
        let table_end = table.base_row + table.rows;
        for &row in rows {
            if row < table.base_row || row >= table_end {
                bail!(
                    "Engram row {row} out of table {module} range [{}..{table_end})",
                    table.base_row
                );
            }
        }
        let n = rows.len();
        let mut out = vec![0u8; n * rb];
        let workers = (n / 256).clamp(1, 16);
        if workers <= 1 {
            let mut buf = [0u8; HY41_ENGRAM_ROW_BYTES];
            for (i, &row) in rows.iter().enumerate() {
                let off = table.byte_off + (row - table.base_row) * rb as u64;
                self.file
                    .read_exact_at(&mut buf[..rb], off)
                    .with_context(|| format!("Engram pread at byte offset {off}"))?;
                out[i * rb..(i + 1) * rb].copy_from_slice(&buf[..rb]);
            }
        } else {
            let rows_per = n.div_ceil(workers);
            let base_row = table.base_row;
            let table_off = table.byte_off;
            let file = &self.file;
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(workers);
                for (w, out_chunk) in out.chunks_mut(rows_per * rb).enumerate() {
                    let start = w * rows_per;
                    let nw = out_chunk.len() / rb;
                    let row_slice = &rows[start..start + nw];
                    handles.push(scope.spawn(move || -> Result<()> {
                        for (i, &row) in row_slice.iter().enumerate() {
                            let off = table_off + (row - base_row) * rb as u64;
                            file.read_exact_at(&mut out_chunk[i * rb..(i + 1) * rb], off)
                                .with_context(|| format!("Engram pread at byte offset {off}"))?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("Engram gather worker panicked"))??;
                }
                Ok(())
            })?;
        }
        Ok((out, valid))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_meta() -> EngramMeta {
        // Values from strata/ref/engram_manifest.json (module 0) and the hybrid pack tables.
        let mults0 = [81_853_575_799_317u64, 39_690_085_502_883, 24_229_915_018_165];
        let primes0 = [
            10_312_007u64, 10_312_021, 10_312_039, 10_312_069, 10_312_091, 10_312_121, 10_312_123,
            10_312_147, 10_312_177, 10_312_187, 10_312_207, 10_312_213, 10_312_229, 10_312_241,
            10_312_249, 10_312_259,
        ];
        let offs0 = [
            0u64, 10_312_007, 20_624_028, 30_936_067, 41_248_136, 51_560_227, 61_872_348,
            72_184_471, 82_496_618, 92_808_795, 103_120_982, 113_433_189, 123_745_402, 134_057_631,
            144_369_872, 154_682_121,
        ];
        let mut multipliers = mults0.to_vec();
        multipliers.extend([0u64; 9]);
        let mut primes = primes0.to_vec();
        primes.extend([1u64; 48]);
        let mut offsets = offs0.to_vec();
        offsets.extend([0u64; 48]);
        EngramMeta {
            layers_0based: vec![1, 11, 21, 31],
            row_bytes: 100,
            pad_compressed_id: 91_804,
            pad_id: 120_002,
            lookup_table_size: 120_818,
            image_token_id: 120_120,
            video_token_id: 120_124,
            multipliers,
            primes,
            offsets,
            tables: vec![EngramTableMeta {
                rows: 164_994_380,
                byte_off: 0,
                base_row: 0,
            }],
            token_map: (0..120_832).map(|i| i as i32).collect(),
            file: PathBuf::from("/nonexistent"),
        }
    }

    #[test]
    fn hash_rows_matches_reference_python_vectors() {
        let meta = fixture_meta();
        // Expected global row ids from the Python EngramTableReader for module 0.
        let toks = [0i32, 1, 2, 42, 120_831, 120_002, 120_832];
        let (rows, valid) = meta.hash_rows(0, &toks);
        let expect_row0: [u64; 16] = [
            1_588_332, 16_713_196, 22_013_987, 32_067_780, 46_328_748, 60_168_705, 65_346_745,
            76_679_532, 90_406_895, 101_182_434, 109_812_291, 113_991_564, 125_393_023,
            141_454_592, 153_528_947, 155_979_995,
        ];
        assert_eq!(&rows[..16], &expect_row0);
        // Token 42 (history 40, 41) -> reference vector.
        let expect_row42: [u64; 16] = [
            9_041_181, 19_243_889, 26_488_135, 35_172_172, 49_827_983, 58_615_256, 67_452_889,
            80_716_042, 87_341_957, 93_118_290, 104_690_676, 114_354_846, 129_825_337,
            138_861_200, 151_765_200, 157_588_871,
        ];
        assert_eq!(&rows[3 * 16..4 * 16], &expect_row42);
        assert_eq!(valid[6 * 16], 0.0);
        // 120002 is the Engram pad token: skipped by `build_ple_inputs` ple_mask.
        assert_eq!(valid[5 * 16], 0.0);
        assert_eq!(valid[4 * 16], 1.0);
    }

    #[test]
    fn hash_rows_skips_image_and_video_tokens_and_maps_past_table_to_pad() {
        let meta = fixture_meta();
        let toks = [120_120i32, 120_124, 120_118, 120_119, 120_818, 7, 120_120];
        let (rows, valid) = meta.hash_rows(0, &toks);
        // image pad (120120) and video pad (120124) rows are masked.
        for idx in [0usize, 1, 6] {
            assert!(valid[idx * 16..(idx + 1) * 16].iter().all(|&v| v == 0.0));
        }
        // image_start/image_end are ordinary prompt tokens with Engram rows.
        for idx in [2usize, 3] {
            assert!(valid[idx * 16..(idx + 1) * 16].iter().all(|&v| v == 1.0));
        }
        // History ids at/above the 120818-entry lookup table hash through the compressed pad id:
        // token 6 (120120) has history [120818, 7] -> [pad_compressed, token_map[7], token_map[120120]].
        let pad = meta.pad_compressed_id as u64;
        let m = &meta.multipliers[..3];
        let c0 = meta.token_map[120_120] as u64;
        let c1 = meta.token_map[7] as u64;
        let c2 = pad;
        let r1 = (c0.wrapping_mul(m[0])) ^ (c1.wrapping_mul(m[1]));
        let r2 = r1 ^ (c2.wrapping_mul(m[2]));
        let mut tok6 = [0u64; 16];
        for h in 0..8 {
            tok6[h] = r1 % meta.primes[h] + meta.offsets[h];
            tok6[8 + h] = r2 % meta.primes[8 + h] + meta.offsets[8 + h];
        }
        assert_eq!(&rows[6 * 16..7 * 16], &tok6);
    }

    #[test]
    fn chunk_and_decode_history_prepend_matches_full_sequence() {
        // The runner hashes each token chunk as `[t-2, t-1, chunk...]` and drops the first two
        // rows; verify that matches hashing the full sequence at every chunk/decode boundary.
        let meta = fixture_meta();
        let seq = [11i32, 42, 7, 19, 120_002, 5, 900, 120_831, 3];
        let (full_rows, full_valid) = meta.hash_rows(0, &seq);
        for start in 0..seq.len() {
            let hist2 = if start >= 2 {
                [seq[start - 2], seq[start - 1]]
            } else if start == 1 {
                [-1, seq[0]]
            } else {
                [-1, -1]
            };
            let mut vt = vec![hist2[0], hist2[1]];
            vt.extend_from_slice(&seq[start..]);
            let (rows, valid) = meta.hash_rows(0, &vt);
            assert_eq!(
                &rows[2 * HY41_ENGRAM_HEADS..],
                &full_rows[start * HY41_ENGRAM_HEADS..],
                "start={start}"
            );
            assert_eq!(
                &valid[2 * HY41_ENGRAM_HEADS..],
                &full_valid[start * HY41_ENGRAM_HEADS..],
                "start={start}"
            );
        }
    }

    #[test]
    fn hash_rows_pad_history_matches_reference() {
        let meta = fixture_meta();
        let toks = [7i32];
        let (rows, valid) = meta.hash_rows(0, &toks);
        // Not asserted against Python here; verify deterministic pad-cid behaviour on t=0.
        let c0 = 7u64;
        let pad = 91_804u64;
        let m = &meta.multipliers[..3];
        let r1 = (c0.wrapping_mul(m[0])) ^ (pad.wrapping_mul(m[1]));
        let r2 = r1 ^ (pad.wrapping_mul(m[2]));
        assert_eq!(rows[0], r1 % meta.primes[0] + meta.offsets[0]);
        assert_eq!(rows[8], r2 % meta.primes[8] + meta.offsets[8]);
        assert_eq!(valid[0], 1.0);
    }

    #[test]
    fn history_shared_across_layers_chunks_and_decode_matches_full_sequence() {
        // Full-sequence reference rows for a 9-token prompt (includes pad/image/high-id tokens).
        let seq = [11i32, 42, 7, 19, 120_002, 5, 900, 120_831, 3];
        let meta = fixture_meta();
        let (full_rows, full_valid) = meta.hash_rows(0, &seq);
        // Chunked prefill (4+3) then single-token decode steps: every Engram layer of each
        // forward must hash with the same forward-start history.
        let split = [4usize, 3, 1, 1];
        let mut start = 0usize;
        let mut stored = [-1i32; 3];
        for &len in &split {
            let end = start + len;
            let hist = initial_engram_history(start as i32, stored, None);
            let tokens = &seq[start..end];
            for _layer in 0..4 {
                let mut vt = Vec::with_capacity(2 + tokens.len());
                vt.push(hist[1]);
                vt.push(hist[2]);
                vt.extend_from_slice(tokens);
                let (rows, valid) = meta.hash_rows(0, &vt);
                assert_eq!(
                    &rows[2 * HY41_ENGRAM_HEADS..],
                    &full_rows[start * HY41_ENGRAM_HEADS..end * HY41_ENGRAM_HEADS],
                    "start={start} end={end}"
                );
                assert_eq!(
                    &valid[2 * HY41_ENGRAM_HEADS..],
                    &full_valid[start * HY41_ENGRAM_HEADS..end * HY41_ENGRAM_HEADS],
                    "start={start} end={end}"
                );
            }
            stored = advance_engram_history(hist, tokens);
            start = end;
        }
        assert_eq!(start, seq.len());
        // Prefix-cache seed takes priority only when the slot was cleared and start_pos > 0.
        assert_eq!(initial_engram_history(2048, [-1; 3], Some([7, 8, 9])), [7, 8, 9]);
        assert_eq!(initial_engram_history(0, [7, 8, 9], Some([1, 2, 3])), [-1; 3]);
    }
}
