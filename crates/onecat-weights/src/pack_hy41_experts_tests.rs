// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Unit tests for the Hy4.1-flash NVFP4 expert slot conversion and
// the ignored real-pack contract driver.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;

use super::experts::{
    EXPERT_BLOCK_BYTES, EXPERT_BLOCKS_PER_ROW, EXPERT_DIM, EXPERT_MATRIX_BYTES,
    EXPERT_SLOT_BYTES, RankLayerBuffers, convert_ggml_block, convert_slot_for_rank,
    decode_ggml_block, decode_planar_block, parse_experts_manifest,
    permute_codes_subblock,
};

struct TmpDir(PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "onecat_hy41_{tag}_{}_{n}",
            std::process::id()
        ));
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

/// Inverse of `pack_ops::qpn2_prepack_nvfp4` for tests: restores planar raw
/// `[n, k/2]` codes and `[n, k/16]` scales from QPN2-prepacked per-expert buffers.
pub(super) fn qpn2_unpack(codes: &[u8], scales: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(n % 32, 0);
    assert_eq!(k % 16, 0);
    let k_half = k / 2;
    let k_groups = k / 16;
    assert_eq!(codes.len(), n * k_half);
    assert_eq!(scales.len(), n * k_groups);
    let mut raw_codes = vec![0u8; n * k_half];
    let mut raw_scales = vec![0u8; n * k_groups];
    let col_from_lane: [usize; 32] = std::array::from_fn(|lane| {
        ((lane >> 2) & 3) * 8 + (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 }
    });
    let logical_k: [usize; 16] = std::array::from_fn(|phys_k| {
        let local_k = phys_k & 7;
        (phys_k & 8) + ((local_k & 3) << 1) + (local_k >> 2)
    });
    for nt in 0..(n / 32) {
        for kt in 0..k_groups {
            let src_tile_c = (nt * k_groups + kt) * 32 * 8;
            let src_tile_s = (nt * k_groups + kt) * 32;
            for (lane, &col) in col_from_lane.iter().enumerate() {
                let row = nt * 32 + col;
                raw_scales[row * k_groups + kt] = scales[src_tile_s + lane];
                for p_pair in 0..8 {
                    let byte = codes[src_tile_c + lane * 8 + p_pair];
                    let nibs = [byte & 0x0F, byte >> 4];
                    for (which, &lk) in [logical_k[p_pair * 2], logical_k[p_pair * 2 + 1]]
                        .iter()
                        .enumerate()
                    {
                        let dst = &mut raw_codes[row * k_half + kt * 8 + lk / 2];
                        if lk & 1 == 0 {
                            *dst = (*dst & 0xF0) | nibs[which];
                        } else {
                            *dst = (*dst & 0x0F) | (nibs[which] << 4);
                        }
                    }
                }
            }
        }
    }
    (raw_codes, raw_scales)
}

/// Decodes one full GGML type-40 NVFP4 matrix `[rows, cols]` to f32 (test reference).
pub(super) fn decode_ggml_matrix(block_bytes: &[u8], rows: usize, cols: usize, gs: f32) -> Vec<f32> {
    let blocks_per_row = cols / 64;
    assert_eq!(block_bytes.len(), rows * blocks_per_row * EXPERT_BLOCK_BYTES);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * EXPERT_BLOCK_BYTES;
            let mut blk = [0u8; EXPERT_BLOCK_BYTES];
            blk.copy_from_slice(&block_bytes[off..off + EXPERT_BLOCK_BYTES]);
            out.extend_from_slice(&decode_ggml_block(&blk, gs));
        }
    }
    out
}

/// Decodes a full planar NVFP4 matrix `[rows, cols]` to f32 (test reference).
pub(super) fn decode_planar_matrix(codes: &[u8], scales: &[u8], rows: usize, cols: usize, gs: f32) -> Vec<f32> {
    let k_half = cols / 2;
    let k_groups = cols / 16;
    let blocks_per_row = cols / 64;
    assert_eq!(codes.len(), rows * k_half);
    assert_eq!(scales.len(), rows * k_groups);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let c = &codes[r * k_half + b * 32..r * k_half + b * 32 + 32];
            let s = &scales[r * k_groups + b * 4..r * k_groups + b * 4 + 4];
            out.extend_from_slice(&decode_planar_block(c, s, gs));
        }
    }
    out
}

#[test]
fn expert_subblock_permutation_matches_known_vector() {
    let block = [0x10u8, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
    let got = permute_codes_subblock(&block);
    assert_eq!(got, [0x20, 0x64, 0xA8, 0xEC, 0x31, 0x75, 0xB9, 0xFD]);
    // Element-level roundtrip through the reference GGML sub-block packing.
    let elems: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut src = [0u8; 8];
    for k in 0..8 {
        src[k] = (elems[k] & 0xF) | (elems[k + 8] << 4);
    }
    let p = permute_codes_subblock(&src);
    let mut back = [0u8; 16];
    for t in 0..4 {
        back[2 * t] = p[t] & 0xF;
        back[2 * t + 1] = p[t] >> 4;
        back[8 + 2 * t] = p[4 + t] & 0xF;
        back[9 + 2 * t] = p[4 + t] >> 4;
    }
    assert_eq!(back, elems);
}

#[test]
fn expert_block_and_slot_roundtrip_is_bit_exact() {
    // One GGML block -> planar block decodes to identical f32 bits.
    let mut block = [0u8; EXPERT_BLOCK_BYTES];
    block[0..4].copy_from_slice(&[0x38, 0x3c, 0x40, 0x30]);
    for (i, b) in block[4..].iter_mut().enumerate() {
        *b = ((i * 73 + 5) % 256) as u8;
    }
    let gs = 0.375f32;
    let (codes, scales) = convert_ggml_block(&block);
    assert_eq!(scales, [0x38, 0x3c, 0x40, 0x30]);
    let a = decode_ggml_block(&block, gs);
    let b = decode_planar_block(&codes, &scales, gs);
    for i in 0..64 {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "i={i}: {} vs {}", a[i], b[i]);
    }

    // Full synthetic slot split across TP=4, reconstruct and compare every block exactly.
    let tp = 4usize;
    let inter_local = EXPERT_DIM / tp;
    let mut slot = vec![0u8; EXPERT_SLOT_BYTES];
    for matrix in 0..3 {
        let base = matrix * EXPERT_MATRIX_BYTES;
        for blk in 0..(EXPERT_DIM * EXPERT_BLOCKS_PER_ROW) {
            let off = base + blk * EXPERT_BLOCK_BYTES;
            slot[off..off + 4].copy_from_slice(&[0x38, 0x3c, 0x40, 0x30]);
            for (j, b) in slot[off + 4..off + EXPERT_BLOCK_BYTES].iter_mut().enumerate() {
                *b = ((blk * 37 + matrix * 91 + j * 13 + 3) % 256) as u8;
            }
        }
    }
    let sg = 0.5f32;
    let su = 0.5f32;
    let sd = 0.25f32;
    let tail = 3 * EXPERT_MATRIX_BYTES;
    slot[tail..tail + 4].copy_from_slice(&sg.to_le_bytes());
    slot[tail + 4..tail + 8].copy_from_slice(&su.to_le_bytes());
    slot[tail + 8..tail + 12].copy_from_slice(&sd.to_le_bytes());

    let mut per_rank: Vec<RankLayerBuffers> = (0..tp)
        .map(|_| RankLayerBuffers::for_experts(1, tp))
        .collect();
    for (rank, buf) in per_rank.iter_mut().enumerate() {
        convert_slot_for_rank(&slot, rank, tp, false, buf).unwrap();
        assert_eq!(buf.w13_gate_gscales, vec![0.5]);
        assert_eq!(buf.w13_up_gscales, vec![0.5]);
        assert_eq!(buf.w2_gscales, vec![0.25]);
        assert_eq!(buf.w13_codes.len(), 2 * inter_local * (EXPERT_DIM / 2));
        assert_eq!(buf.w13_scales.len(), 2 * inter_local * (EXPERT_DIM / 16));
        assert_eq!(buf.w2_codes.len(), EXPERT_DIM * (inter_local / 2));
        assert_eq!(buf.w2_scales.len(), EXPERT_DIM * (inter_local / 16));
    }
    let check_block = |src_matrix: usize, block_idx: usize, codes: &[u8], scales: &[u8], gs: f32| {
        let off = src_matrix * EXPERT_MATRIX_BYTES + block_idx * EXPERT_BLOCK_BYTES;
        let mut blk = [0u8; EXPERT_BLOCK_BYTES];
        blk.copy_from_slice(&slot[off..off + EXPERT_BLOCK_BYTES]);
        let expected = decode_ggml_block(&blk, gs);
        let actual = decode_planar_block(codes, scales, gs);
        for i in 0..64 {
            assert_eq!(
                expected[i].to_bits(),
                actual[i].to_bits(),
                "matrix={src_matrix} block={block_idx} elem={i}"
            );
        }
    };
    // Gate and up rows.
    for gr in 0..EXPERT_DIM {
        let rank = gr / inter_local;
        let lr = gr % inter_local;
        let rank_buf = &per_rank[rank];
        for bc in 0..EXPERT_BLOCKS_PER_ROW {
            let codes = &rank_buf.w13_codes[lr * (EXPERT_DIM / 2) + bc * 32..][..32];
            let scales = &rank_buf.w13_scales[lr * (EXPERT_DIM / 16) + bc * 4..][..4];
            check_block(0, gr * EXPERT_BLOCKS_PER_ROW + bc, codes, scales, sg);
            let up_lr = inter_local + lr;
            let codes = &rank_buf.w13_codes[up_lr * (EXPERT_DIM / 2) + bc * 32..][..32];
            let scales = &rank_buf.w13_scales[up_lr * (EXPERT_DIM / 16) + bc * 4..][..4];
            check_block(1, gr * EXPERT_BLOCKS_PER_ROW + bc, codes, scales, su);
        }
    }
    // Down rows / column blocks.
    let blocks_per_rank = EXPERT_BLOCKS_PER_ROW / tp;
    for dr in 0..EXPERT_DIM {
        for db in 0..EXPERT_BLOCKS_PER_ROW {
            let rank = db / blocks_per_rank;
            let lb = db % blocks_per_rank;
            let rank_buf = &per_rank[rank];
            let codes = &rank_buf.w2_codes[dr * (inter_local / 2) + lb * 32..][..32];
            let scales = &rank_buf.w2_scales[dr * (inter_local / 16) + lb * 4..][..4];
            check_block(2, dr * EXPERT_BLOCKS_PER_ROW + db, codes, scales, sd);
        }
    }
}

#[test]
fn expert_gate_up_scales_preserved_and_experts_manifest_validates() {
    // gate_scale=0.5, up_scale=1.0: block-scale bytes stay untouched; both f32 scales are kept.
    let mut slot = vec![0u8; EXPERT_SLOT_BYTES];
    for matrix in 0..3 {
        let base = matrix * EXPERT_MATRIX_BYTES;
        for blk in 0..(EXPERT_DIM * EXPERT_BLOCKS_PER_ROW) {
            let off = base + blk * EXPERT_BLOCK_BYTES;
            slot[off..off + 4].copy_from_slice(&[0x38, 0x38, 0x38, 0x38]);
            for (j, b) in slot[off + 4..off + EXPERT_BLOCK_BYTES]
                .iter_mut()
                .enumerate()
            {
                *b = ((blk + j * 17) % 256) as u8;
            }
        }
    }
    let tail = 3 * EXPERT_MATRIX_BYTES;
    slot[tail..tail + 4].copy_from_slice(&0.5f32.to_le_bytes());
    slot[tail + 4..tail + 8].copy_from_slice(&1.0f32.to_le_bytes());
    slot[tail + 8..tail + 12].copy_from_slice(&0.25f32.to_le_bytes());
    let mut buf = RankLayerBuffers::for_experts(1, 4);
    convert_slot_for_rank(&slot, 0, 4, false, &mut buf).unwrap();
    assert_eq!(buf.w13_gate_gscales, vec![0.5]);
    assert_eq!(buf.w13_up_gscales, vec![1.0]);
    assert_eq!(buf.w2_gscales, vec![0.25]);
    // Gate and up block scales stay exactly the source UE4M3 bytes (0x38 = 1.0).
    assert_eq!(&buf.w13_scales[0..4], &[0x38, 0x38, 0x38, 0x38]);
    let inter_local = EXPERT_DIM / 4;
    assert_eq!(
        &buf.w13_scales[inter_local * (EXPERT_DIM / 16)..inter_local * (EXPERT_DIM / 16) + 4],
        &[0x38, 0x38, 0x38, 0x38]
    );
    // Decoded gate and up values equal original decoded values exactly with their own scales.
    for bc in 0..EXPERT_BLOCKS_PER_ROW {
        let off = bc * EXPERT_BLOCK_BYTES;
        let mut blk = [0u8; EXPERT_BLOCK_BYTES];
        blk.copy_from_slice(&slot[off..off + EXPERT_BLOCK_BYTES]);
        let gate_expected = decode_ggml_block(&blk, 0.5);
        let gate_actual = decode_planar_block(
            &buf.w13_codes[bc * 32..bc * 32 + 32],
            &buf.w13_scales[bc * 4..bc * 4 + 4],
            0.5,
        );
        let up_src_off = EXPERT_MATRIX_BYTES + off;
        let mut up_blk = [0u8; EXPERT_BLOCK_BYTES];
        up_blk.copy_from_slice(&slot[up_src_off..up_src_off + EXPERT_BLOCK_BYTES]);
        let up_expected = decode_ggml_block(&up_blk, 1.0);
        let up_off = inter_local * (EXPERT_DIM / 2) + bc * 32;
        let up_s_off = inter_local * (EXPERT_DIM / 16) + bc * 4;
        let up_actual = decode_planar_block(
            &buf.w13_codes[up_off..up_off + 32],
            &buf.w13_scales[up_s_off..up_s_off + 4],
            1.0,
        );
        for i in 0..64 {
            assert_eq!(gate_expected[i].to_bits(), gate_actual[i].to_bits());
            assert_eq!(up_expected[i].to_bits(), up_actual[i].to_bits());
        }
    }

    let tmp = TmpDir::new("experts_manifest");
    let manifest = json!({
        "slot_bytes": EXPERT_SLOT_BYTES,
        "layers": 41,
        "experts_per_layer": 512,
    });
    let path = tmp.path().join("experts_quantized.json");
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let spec = parse_experts_manifest(&path, 41).unwrap();
    assert_eq!(spec.slot_bytes, EXPERT_SLOT_BYTES);
    assert_eq!(spec.layers, 41);
    assert_eq!(spec.experts_per_layer, 512);
    let bad = tmp.path().join("bad.json");
    fs::write(&bad, serde_json::to_vec(&json!({"slot_bytes": 10, "layers": 41, "experts_per_layer": 512})).unwrap()).unwrap();
    assert!(parse_experts_manifest(&bad, 41).is_err());
}

#[test]
fn expert_qpn2_prepack_roundtrips_raw_and_preserves_values() {
    // Synthetic slot with non-trivial E4M3 scales and code nibbles.
    let mut slot = vec![0u8; EXPERT_SLOT_BYTES];
    for matrix in 0..3 {
        let base = matrix * EXPERT_MATRIX_BYTES;
        for blk in 0..(EXPERT_DIM * EXPERT_BLOCKS_PER_ROW) {
            let off = base + blk * EXPERT_BLOCK_BYTES;
            slot[off..off + 4].copy_from_slice(&[0x38, 0x3c, 0x40, 0x30]);
            for (j, b) in slot[off + 4..off + EXPERT_BLOCK_BYTES]
                .iter_mut()
                .enumerate()
            {
                *b = ((blk * 29 + matrix * 53 + j * 11 + 7) % 256) as u8;
            }
        }
    }
    let tail = 3 * EXPERT_MATRIX_BYTES;
    slot[tail..tail + 4].copy_from_slice(&0.5f32.to_le_bytes());
    slot[tail + 4..tail + 8].copy_from_slice(&1.0f32.to_le_bytes());
    slot[tail + 8..tail + 12].copy_from_slice(&0.25f32.to_le_bytes());

    let tp = 4usize;
    let inter_local = EXPERT_DIM / tp;
    let mut raw = RankLayerBuffers::for_experts(1, tp);
    let mut qpn = RankLayerBuffers::for_experts(1, tp);
    convert_slot_for_rank(&slot, 0, tp, false, &mut raw).unwrap();
    convert_slot_for_rank(&slot, 0, tp, true, &mut qpn).unwrap();
    // Same shapes, bytes and dual global scales; only code/scale byte order differs.
    assert_eq!(raw.w13_codes.len(), qpn.w13_codes.len());
    assert_eq!(raw.w13_scales.len(), qpn.w13_scales.len());
    assert_eq!(raw.w2_codes.len(), qpn.w2_codes.len());
    assert_eq!(raw.w2_scales.len(), qpn.w2_scales.len());
    assert_eq!(qpn.w13_gate_gscales, vec![0.5]);
    assert_eq!(qpn.w13_up_gscales, vec![1.0]);
    assert_eq!(qpn.w2_gscales, vec![0.25]);
    assert_eq!(qpn.w13_codes.len(), 2 * inter_local * (EXPERT_DIM / 2));
    assert_eq!(qpn.w13_scales.len(), 2 * inter_local * (EXPERT_DIM / 16));
    assert_eq!(qpn.w2_codes.len(), EXPERT_DIM * (inter_local / 2));
    assert_eq!(qpn.w2_scales.len(), EXPERT_DIM * (inter_local / 16));
    // QPN2 layout is tile-permuted (not byte-identical to raw).
    assert_ne!(raw.w13_codes, qpn.w13_codes);
    assert_ne!(raw.w2_scales, qpn.w2_scales);

    // Unpacking inverses the QPN2 tile permutation exactly for each per-expert matrix.
    let (u13c, u13s) = qpn2_unpack(&qpn.w13_codes, &qpn.w13_scales, 2 * inter_local, EXPERT_DIM);
    assert_eq!(u13c, raw.w13_codes);
    assert_eq!(u13s, raw.w13_scales);
    let (u2c, u2s) = qpn2_unpack(&qpn.w2_codes, &qpn.w2_scales, EXPERT_DIM, inter_local);
    assert_eq!(u2c, raw.w2_codes);
    assert_eq!(u2s, raw.w2_scales);

    // Decoding the unpacked QPN2 bytes reproduces the source slot values bit-exactly.
    for bc in 0..EXPERT_BLOCKS_PER_ROW {
        let off = bc * EXPERT_BLOCK_BYTES;
        let mut blk = [0u8; EXPERT_BLOCK_BYTES];
        blk.copy_from_slice(&slot[off..off + EXPERT_BLOCK_BYTES]);
        let gate_expected = decode_ggml_block(&blk, 0.5);
        let gate_actual = decode_planar_block(
            &u13c[bc * 32..bc * 32 + 32],
            &u13s[bc * 4..bc * 4 + 4],
            0.5,
        );
        let up_src_off = EXPERT_MATRIX_BYTES + off;
        let mut up_blk = [0u8; EXPERT_BLOCK_BYTES];
        up_blk.copy_from_slice(&slot[up_src_off..up_src_off + EXPERT_BLOCK_BYTES]);
        let up_expected = decode_ggml_block(&up_blk, 1.0);
        let up_row = inter_local;
        let up_c = up_row * (EXPERT_DIM / 2) + bc * 32;
        let up_s = up_row * (EXPERT_DIM / 16) + bc * 4;
        let up_actual = decode_planar_block(&u13c[up_c..up_c + 32], &u13s[up_s..up_s + 4], 1.0);
        for i in 0..64 {
            assert_eq!(gate_expected[i].to_bits(), gate_actual[i].to_bits());
            assert_eq!(up_expected[i].to_bits(), up_actual[i].to_bits());
        }
    }
    // Rank 0 owns down column blocks 0..(24/tp)=0..6 of row 0.
    for bc in 0..(EXPERT_BLOCKS_PER_ROW / tp) {
        let off = 2 * EXPERT_MATRIX_BYTES + bc * EXPERT_BLOCK_BYTES;
        let mut blk = [0u8; EXPERT_BLOCK_BYTES];
        blk.copy_from_slice(&slot[off..off + EXPERT_BLOCK_BYTES]);
        let down_expected = decode_ggml_block(&blk, 0.25);
        let down_actual =
            decode_planar_block(&u2c[bc * 32..bc * 32 + 32], &u2s[bc * 4..bc * 4 + 4], 0.25);
        for i in 0..64 {
            assert_eq!(down_expected[i].to_bits(), down_actual[i].to_bits());
        }
    }
}
