// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit test for native HQ8-32M dense shard emission (codes/scales,
// TP column/row boundaries, replicated dedup, header flag, layout metadata).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;

use crate::format::ONECW_FLAG_HQ8_DENSE;
use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::{OnecwFile, OnecwWriter};

use super::Hy41DenseMode;
use super::dense::{decode_hq8_rows, emit_dense_replicated, emit_dense_sharded};
use super::hq8::{hq8_scales_name, slice_hq8_blocks};

struct TmpDir(PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("onecat_hy41_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn hq8_dense_shards_preserve_codes_scales_and_layout() {
    assert_eq!(
        hq8_scales_name("model.layers.0.self_attn.q_b_proj.weight"),
        "model.layers.0.self_attn.q_b_proj.hq8_scales"
    );
    assert_eq!(hq8_scales_name("lm_head.weight"), "lm_head.hq8_scales");
    assert_eq!(Hy41DenseMode::default(), Hy41DenseMode::Hq8);
    assert_eq!(Hy41DenseMode::Hq8.as_str(), "hq8");
    assert_eq!(Hy41DenseMode::F16.as_str(), "f16");

    // Row-parallel block slicing keeps row-major [rows, block_count*32] codes and
    // [rows, block_count] FP16 scales; out-of-range payloads are rejected.
    let codes: Vec<u8> = (0..2 * 64).map(|i| (i % 251) as u8).collect();
    let scales: Vec<u8> = (0..2 * 2 * 2).map(|i| (0x10 + i) as u8).collect();
    let (c, s) = slice_hq8_blocks(&codes, &scales, 2, 64, 1, 1).unwrap();
    assert_eq!(c.len(), 2 * 32);
    assert_eq!(s.len(), 2 * 2);
    for r in 0..2 {
        assert_eq!(&c[r * 32..(r + 1) * 32], &codes[r * 64 + 32..r * 64 + 64]);
        assert_eq!(&s[r * 2..(r + 1) * 2], &scales[r * 4 + 2..r * 4 + 4]);
    }
    assert!(slice_hq8_blocks(&codes, &scales, 2, 64, 1, 2).is_err());
    assert!(slice_hq8_blocks(&codes[..127], &scales, 2, 64, 1, 1).is_err());

    // Same 3-entry fixture as the F16 sharding test (col-parallel q_b, row-parallel o_proj,
    // replicated lm_head) emitted in native HQ8 mode over TP=2.
    let tmp = TmpDir::new("dense_hq8_split");
    let rows = 4usize;
    let cols = 64usize;
    let mut src_codes = vec![0u8; rows * cols];
    for (i, b) in src_codes.iter_mut().enumerate() {
        *b = (((i * 29 + 7) % 255) as i32 - 127) as i8 as u8;
    }
    let mut src_scales = vec![0u8; rows * 2 * 2];
    for (i, chunk) in src_scales.chunks_exact_mut(2).enumerate() {
        chunk.copy_from_slice(&f32_to_f16(0.25 + 0.05 * i as f32).to_le_bytes());
    }
    let header_bytes = 256u64;
    let mut payload = Vec::new();
    let names = [
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "lm_head.weight",
    ];
    let mut entries = Vec::new();
    for name in names {
        while !(header_bytes + payload.len() as u64).is_multiple_of(256) {
            payload.push(0);
        }
        let codes_off = header_bytes + payload.len() as u64;
        payload.extend_from_slice(&src_codes);
        while !(header_bytes + payload.len() as u64).is_multiple_of(256) {
            payload.push(0);
        }
        let scales_off = header_bytes + payload.len() as u64;
        payload.extend_from_slice(&src_scales);
        entries.push(json!({
            "name": name, "rows": rows, "cols": cols,
            "codes_off": codes_off, "scales_off": scales_off,
            "codes_bytes": src_codes.len(), "scales_bytes": src_scales.len(),
        }));
    }
    let data_bytes = payload.len() as u64;
    let total = header_bytes + data_bytes;
    let mut file_bytes = vec![0u8; total as usize];
    let hdr = [
        b"HQ8PACK1".as_slice(),
        &1u32.to_le_bytes(),
        &(header_bytes as u32).to_le_bytes(),
        &3u32.to_le_bytes(),
        &1u32.to_le_bytes(),
        &header_bytes.to_le_bytes(),
        &data_bytes.to_le_bytes(),
        &total.to_le_bytes(),
        &32u32.to_le_bytes(),
        &32u32.to_le_bytes(),
        &1u32.to_le_bytes(),
        &0u32.to_le_bytes(),
    ]
    .concat();
    file_bytes[..64].copy_from_slice(&hdr);
    file_bytes[header_bytes as usize..].copy_from_slice(&payload);
    let dense_path = tmp.path().join("dense.hq8");
    fs::write(&dense_path, &file_bytes).unwrap();
    let manifest_path = tmp.path().join("dense_hq8_manifest.json");
    let manifest = json!({
        "magic": "HQ8PACK1", "header_bytes": header_bytes, "bytes": total, "count": 3,
        "entries": entries,
    });
    fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let out = tmp.path().join("out");
    fs::create_dir_all(&out).unwrap();
    let tp = 2usize;
    let mut writers: Vec<OnecwWriter> = (0..tp)
        .map(|r| {
            OnecwWriter::create(
                out.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                "test",
                true,
                false,
            )
            .unwrap()
        })
        .collect();
    for w in &mut writers {
        w.add_header_flag(ONECW_FLAG_HQ8_DENSE);
    }
    assert_eq!(
        emit_dense_replicated(
            &mut writers,
            &dense_path,
            &manifest_path,
            Hy41DenseMode::Hq8,
            2
        )
        .unwrap(),
        1
    );
    for w in &mut writers {
        w.finish_replicated_phase().unwrap();
    }
    assert_eq!(
        emit_dense_sharded(
            &mut writers,
            &dense_path,
            &manifest_path,
            Hy41DenseMode::Hq8,
            tp,
            2
        )
        .unwrap(),
        2
    );
    for w in writers {
        w.finish().unwrap();
    }

    let mut full = vec![0u8; rows * cols * 2];
    decode_hq8_rows(&src_codes, &src_scales, rows, cols, &mut full).unwrap();
    let f = [
        OnecwFile::open(&out.join("rank0.1cw")).unwrap(),
        OnecwFile::open(&out.join("rank1.1cw")).unwrap(),
    ];
    for (r, file) in f.iter().enumerate() {
        assert_ne!(file.header().flags & ONECW_FLAG_HQ8_DENSE, 0);
        assert_ne!(
            file.header().flags & crate::format::ONECW_FLAG_REPLICATED_OMITTED,
            0
        );
        // 3 dense entries x (codes + separate scales tensor) per rank.
        assert_eq!(file.manifest().tensors.len(), 6);

        // Column-parallel q_b: rows [r*2, r*2+2), all 64 cols.
        let qb_name = "model.layers.0.self_attn.q_b_proj.weight";
        let qb = file.tensor(qb_name).unwrap();
        assert_eq!(qb.dtype, "hq8");
        assert_eq!(qb.layout, "hq8_wht32");
        assert_eq!(qb.shape, vec![2, 64]);
        assert_eq!(qb.nbytes, 2 * 64);
        assert!(!qb.replicated);
        let qb_c = file.read_tensor_bytes(qb_name).unwrap().unwrap();
        assert_eq!(qb_c, src_codes[r * 2 * cols..(r * 2 + 2) * cols]);
        let qb_s_name = hq8_scales_name(qb_name);
        let qbs = file.tensor(&qb_s_name).unwrap();
        assert_eq!(qbs.dtype, "fp16");
        assert_eq!(qbs.layout, "row_major");
        assert_eq!(qbs.shape, vec![2, 2]);
        assert_eq!(qbs.nbytes, 2 * 2 * 2);
        assert!(!qbs.replicated);
        let qb_s = file.read_tensor_bytes(&qb_s_name).unwrap().unwrap();
        assert_eq!(qb_s, src_scales[r * 2 * 4..(r * 2 + 2) * 4]);
        let mut qb_dec = vec![0u8; 2 * 64 * 2];
        decode_hq8_rows(&qb_c, &qb_s, 2, 64, &mut qb_dec).unwrap();
        assert_eq!(qb_dec, full[r * 2 * cols * 2..(r * 2 + 2) * cols * 2]);

        // Row-parallel o_proj: all 4 rows, cols [r*32, r*32+32).
        let op_name = "model.layers.0.self_attn.o_proj.weight";
        let op = file.tensor(op_name).unwrap();
        assert_eq!(op.dtype, "hq8");
        assert_eq!(op.layout, "hq8_wht32");
        assert_eq!(op.shape, vec![4, 32]);
        assert_eq!(op.nbytes, 4 * 32);
        assert!(!op.replicated);
        let op_c = file.read_tensor_bytes(op_name).unwrap().unwrap();
        let mut expect_c = Vec::new();
        for row in 0..rows {
            expect_c.extend_from_slice(&src_codes[row * cols + r * 32..row * cols + r * 32 + 32]);
        }
        assert_eq!(op_c, expect_c);
        let op_s_name = hq8_scales_name(op_name);
        let ops = file.tensor(&op_s_name).unwrap();
        assert_eq!(ops.dtype, "fp16");
        assert_eq!(ops.layout, "row_major");
        assert_eq!(ops.shape, vec![4, 1]);
        assert_eq!(ops.nbytes, 4 * 2);
        let op_s = file.read_tensor_bytes(&op_s_name).unwrap().unwrap();
        let mut expect_s = Vec::new();
        for row in 0..rows {
            expect_s.extend_from_slice(&src_scales[row * 4 + r * 2..row * 4 + r * 2 + 2]);
        }
        assert_eq!(op_s, expect_s);
        let mut op_dec = vec![0u8; rows * 32 * 2];
        decode_hq8_rows(&op_c, &op_s, rows, 32, &mut op_dec).unwrap();
        for row in 0..rows {
            let off = row * 32 * 2;
            let full_off = row * cols * 2 + r * 32 * 2;
            assert_eq!(op_dec[off..off + 64], full[full_off..full_off + 64]);
        }

        // Replicated lm_head: both tensors on every rank manifest, payload only on rank 0.
        let lm = file.tensor("lm_head.weight").unwrap();
        assert_eq!(lm.dtype, "hq8");
        assert_eq!(lm.layout, "hq8_wht32");
        assert_eq!(lm.shape, vec![4, 64]);
        assert_eq!(lm.nbytes, (rows * cols) as u64);
        assert!(lm.replicated);
        let lms = file.tensor("lm_head.hq8_scales").unwrap();
        assert_eq!(lms.dtype, "fp16");
        assert_eq!(lms.layout, "row_major");
        assert_eq!(lms.shape, vec![4, 2]);
        assert_eq!(lms.nbytes, (rows * 2 * 2) as u64);
        assert!(lms.replicated);
        let lm_bytes = file.read_tensor_bytes("lm_head.weight").unwrap();
        let lms_bytes = file.read_tensor_bytes("lm_head.hq8_scales").unwrap();
        if r == 0 {
            assert_eq!(lm_bytes.unwrap(), src_codes);
            assert_eq!(lms_bytes.unwrap(), src_scales);
        } else {
            assert!(
                lm_bytes.is_none(),
                "rank>0 replicated codes should be deduped"
            );
            assert!(
                lms_bytes.is_none(),
                "rank>0 replicated scales should be deduped"
            );
        }
    }
}
