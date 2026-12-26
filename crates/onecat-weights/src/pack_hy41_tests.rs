// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat-loc-exempt: cohesive Hy4.1-flash DFly2.1 drafter state machine, target verify and MTP sync
// 1Cat-vLLM 2.1.0 — Unit tests for the Hy4.1-flash hybrid packer (Dense HQ8 dequant and TP
// sharding, manifest parsing, rest filtering, Engram metadata, and family detection).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::dense::{
    DenseShard, INV_SQRT32, classify_dense_name, decode_hq8_blocks, decode_hq8_rows,
    emit_dense_replicated, emit_dense_sharded, load_dense_manifest,
};
use super::engram::{HY41_ENGRAM_MULTIPLIERS, build_engram_meta};
use super::rest::{is_dfly_key, is_vision_key};
use super::{Hy41DenseMode, Hy41PackOptions, Hy41Spec, experts, is_hy41_hybrid_value};
use crate::format::ONECW_FLAG_QPN2_PREPACKED;
use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::onecw_writer::{OnecwFile, OnecwWriter};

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

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn write_dense_fixture(dir: &Path, rows: usize, cols: usize, codes: &[u8], scales: &[u8]) -> (PathBuf, PathBuf) {
    assert_eq!(codes.len(), rows * cols);
    assert_eq!(scales.len(), rows * (cols / 32) * 2);
    let header_bytes = 256u64;
    let codes_off = header_bytes;
    let scales_off = codes_off + codes.len() as u64;
    assert_eq!(scales_off % 256, 0, "fixture scales offset must be 256-aligned");
    let data_bytes = (scales_off - codes_off) + scales.len() as u64;
    let total_bytes = header_bytes + data_bytes;
    let mut file_bytes = vec![0u8; total_bytes as usize];
    let hdr = [
        b"HQ8PACK1".as_slice(),
        &1u32.to_le_bytes(),
        &(header_bytes as u32).to_le_bytes(),
        &1u32.to_le_bytes(),
        &1u32.to_le_bytes(),
        &header_bytes.to_le_bytes(),
        &data_bytes.to_le_bytes(),
        &total_bytes.to_le_bytes(),
        &32u32.to_le_bytes(),
        &32u32.to_le_bytes(),
        &1u32.to_le_bytes(),
        &0u32.to_le_bytes(),
    ]
    .concat();
    assert_eq!(hdr.len(), 64);
    file_bytes[..64].copy_from_slice(&hdr);
    file_bytes[codes_off as usize..scales_off as usize].copy_from_slice(codes);
    file_bytes[scales_off as usize..scales_off as usize + scales.len()].copy_from_slice(scales);
    let dense_path = dir.join("dense.hq8");
    fs::write(&dense_path, &file_bytes).unwrap();
    let manifest = json!({
        "magic": "HQ8PACK1",
        "header_bytes": header_bytes,
        "bytes": total_bytes,
        "count": 1,
        "entries": [{
            "name": "model.layers.0.self_attn.q_a_proj.weight",
            "rows": rows,
            "cols": cols,
            "codes_off": codes_off,
            "scales_off": scales_off,
            "codes_bytes": codes.len(),
            "scales_bytes": scales.len(),
        }]
    });
    let manifest_path = dir.join("dense_hq8_manifest.json");
    fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    (dense_path, manifest_path)
}

#[test]
fn detects_hy41_hybrid_config_and_ignores_other_families() {
    let hy = json!({
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": {"model_type": "hy_v4_flash", "num_hidden_layers": 42},
        "hy41_quant": {"packs": {"dense": {"file": "dense.hq8"}}}
    });
    assert!(is_hy41_hybrid_value(&hy));
    let text_only = json!({"text_config": {"model_type": "hy_v4_flash"}});
    assert!(is_hy41_hybrid_value(&text_only));
    let quant_only = json!({"model_type": "other", "hy41_quant": {}});
    assert!(is_hy41_hybrid_value(&quant_only));
    let qwen = json!({"architectures": ["Qwen4MoeForCausalLM"], "model_type": "qwen4_moe"});
    assert!(!is_hy41_hybrid_value(&qwen));
    let deepseek = json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v4",
        "text_config": {"model_type": "deepseek_v4"}
    });
    assert!(!is_hy41_hybrid_value(&deepseek));
}

#[test]
fn inv_sqrt32_and_wht32_match_reference_properties() {
    assert_eq!(INV_SQRT32.to_bits(), 0x3e35_04f3);
    let mut v = [0f32; 32];
    v[0] = 1.0;
    let mut w = v;
    super::dense::wht32_inplace(&mut w);
    for &x in &w {
        assert!((x - INV_SQRT32).abs() < 1e-7);
    }
    // Symmetric + involutive for arbitrary input.
    let mut x = [0f32; 32];
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = ((i * 37 % 23) as f32 - 11.0) * 0.25;
    }
    let mut y = x;
    for _ in 0..2 {
        super::dense::wht32_inplace(&mut y);
    }
    for i in 0..32 {
        assert!((y[i] - x[i]).abs() < 1e-5, "i={i}: {} vs {}", y[i], x[i]);
    }
}

#[test]
fn decode_hq8_block_matches_direct_hadamard_and_block_ranges() {
    // Simple delta block: codes[0] = 127 with fp16 scale 1.0 -> every output is 127/sqrt(32).
    let mut codes = vec![0u8; 32];
    codes[0] = 127;
    let mut scales = vec![0u8; 2];
    scales.copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    let mut out = vec![0u8; 64];
    decode_hq8_rows(&codes, &scales, 1, 32, &mut out).unwrap();
    let expected_bits = f32_to_f16(127.0 * INV_SQRT32).to_le_bytes();
    for j in 0..32 {
        assert_eq!(&out[j * 2..j * 2 + 2], &expected_bits, "delta j={j}");
    }

    // Random block: compare against direct H32 matrix-vector product in f32, allowing 1 fp16 ULP.
    let rows = 8usize;
    let cols = 64usize;
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![0u8; rows * (cols / 32) * 2];
    for (i, b) in codes.iter_mut().enumerate() {
        *b = ((i as i32 * 53 + 17) % 255 - 127) as i8 as u8;
    }
    for (i, chunk) in scales.chunks_exact_mut(2).enumerate() {
        let s = 0.01 + (i as f32) * 0.003;
        chunk.copy_from_slice(&f32_to_f16(s).to_le_bytes());
    }
    let mut out = vec![0u8; rows * cols * 2];
    decode_hq8_rows(&codes, &scales, rows, cols, &mut out).unwrap();
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let d = f16_to_f32(u16::from_le_bytes([
                scales[(r * (cols / 32) + b) * 2],
                scales[(r * (cols / 32) + b) * 2 + 1],
            ]));
            let mut v = [0f32; 32];
            for j in 0..32 {
                v[j] = (codes[r * cols + b * 32 + j] as i8 as f32) * d;
            }
            let mut direct = [0f32; 32];
            for i in 0..32 {
                let mut s = 0f32;
                for j in 0..32 {
                    let sign = if ((i & j) as u32).count_ones() % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    s += sign * v[j];
                }
                direct[i] = s * INV_SQRT32;
            }
            for j in 0..32 {
                let off = (r * cols + b * 32 + j) * 2;
                let actual = f16_to_f32(u16::from_le_bytes([out[off], out[off + 1]]));
                let exp = direct[j];
                let step = (exp.abs() * 2f32.powi(-10)).max(1e-6);
                assert!(
                    (actual - exp).abs() <= 1.25 * step,
                    "r={r} b={b} j={j} actual={actual} expected={exp}"
                );
            }
        }
    }

    // Column block range splitting must be bit-identical to the full decode.
    let mut half0 = vec![0u8; rows * 32 * 2];
    let mut half1 = vec![0u8; rows * 32 * 2];
    decode_hq8_blocks(&codes, &scales, rows, cols, 0, 1, &mut half0).unwrap();
    decode_hq8_blocks(&codes, &scales, rows, cols, 1, 1, &mut half1).unwrap();
    for r in 0..rows {
        let full_row = &out[r * cols * 2..(r + 1) * cols * 2];
        assert_eq!(&full_row[..64], &half0[r * 64..(r + 1) * 64]);
        assert_eq!(&full_row[64..], &half1[r * 64..(r + 1) * 64]);
    }
}

#[test]
fn dense_manifest_roundtrip_and_validation() {
    let tmp = TmpDir::new("dense_manifest");
    let rows = 8usize;
    let cols = 32usize;
    let mut codes = vec![0u8; rows * cols];
    for (i, b) in codes.iter_mut().enumerate() {
        *b = (i as i8).wrapping_mul(3) as u8;
    }
    let mut scales = vec![0u8; rows * 2];
    for chunk in scales.chunks_exact_mut(2) {
        chunk.copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    }
    let (dense_path, manifest_path) = write_dense_fixture(tmp.path(), rows, cols, &codes, &scales);
    let (manifest, hdr) = load_dense_manifest(&dense_path, &manifest_path).unwrap();
    assert_eq!(manifest.count, 1);
    assert_eq!(manifest.entries[0].name, "model.layers.0.self_attn.q_a_proj.weight");
    assert_eq!(hdr.wht_group, 32);
    assert_eq!(hdr.codec, 1);

    // Corrupt magic -> reject.
    let mut bad = fs::read(&dense_path).unwrap();
    bad[0] = b'X';
    let bad_path = tmp.path().join("bad.hq8");
    fs::write(&bad_path, &bad).unwrap();
    assert!(load_dense_manifest(&bad_path, &manifest_path).is_err());

    // Emit replicated FP16 through writers and read it back with OnecwFile.
    let out = tmp.path().join("out");
    fs::create_dir_all(&out).unwrap();
    let mut writers: Vec<OnecwWriter> = (0..2)
        .map(|r| {
            OnecwWriter::create(
                out.join(format!("rank{r}.1cw")),
                r,
                2,
                2,
                1,
                "test",
                true,
                false,
            )
            .unwrap()
        })
        .collect();
    let n = emit_dense_replicated(
        &mut writers,
        &dense_path,
        &manifest_path,
        Hy41DenseMode::F16,
        2,
    )
    .unwrap();
    assert_eq!(n, 1);
    for w in &mut writers {
        w.finish_replicated_phase().unwrap();
    }
    let stats: Vec<_> = writers.into_iter().map(|w| w.finish().unwrap()).collect();
    let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    let t = f0.tensor("model.layers.0.self_attn.q_a_proj.weight").unwrap();
    assert_eq!(t.shape, vec![rows as i64, cols as i64]);
    assert!(t.replicated);
    let bytes = f0.read_tensor_bytes("model.layers.0.self_attn.q_a_proj.weight").unwrap().unwrap();
    let mut expected = vec![0u8; rows * cols * 2];
    decode_hq8_rows(&codes, &scales, rows, cols, &mut expected).unwrap();
    assert_eq!(bytes, expected);
    let f1 = OnecwFile::open(&out.join("rank1.1cw")).unwrap();
    assert!(f1.read_tensor_bytes("model.layers.0.self_attn.q_a_proj.weight").unwrap().is_none());
    assert_eq!(stats[0].tensor_count, 1);
}

#[test]
fn dense_sharding_classification_and_row_col_splits_are_exact() {
    assert_eq!(classify_dense_name("model.layers.0.self_attn.q_b_proj.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.41.self_attn.kv_b_proj.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.7.self_attn.linear_gate.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.0.mlp.gate_proj.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.0.mlp.up_proj.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.12.mlp.shared_experts.gate_proj.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.12.mlp.shared_experts.up_proj.weight"), DenseShard::ColParallel);
    assert_eq!(classify_dense_name("model.layers.0.self_attn.o_proj.weight"), DenseShard::RowParallel);
    assert_eq!(classify_dense_name("model.layers.33.self_attn.o_proj.weight"), DenseShard::RowParallel);
    assert_eq!(classify_dense_name("model.layers.0.mlp.down_proj.weight"), DenseShard::RowParallel);
    assert_eq!(classify_dense_name("model.layers.12.mlp.shared_experts.down_proj.weight"), DenseShard::RowParallel);
    for rep in [
        "lm_head.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.9.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.9.self_attn.compressed_indexer.query_projection.weight",
        "model.layers.9.mlp.routed_expert_down_proj.weight",
        "model.layers.9.mlp.routed_expert_up_proj.weight",
        "model.layers.1.engram_layer.key_projs.0.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.bias",
    ] {
        assert_eq!(classify_dense_name(rep), DenseShard::Replicated, "{rep}");
    }

    // Synthetic 4-row x 64-col fp16 tensor split over TP=2:
    // col-parallel splits rows 2/2, row-parallel splits blocks 1/1 (32 cols each).
    let tmp = TmpDir::new("dense_split");
    let rows = 4usize;
    let cols = 64usize;
    let mut codes = vec![0u8; rows * cols];
    for (i, b) in codes.iter_mut().enumerate() {
        *b = (((i * 29 + 7) % 255) as i32 - 127) as i8 as u8;
    }
    let mut scales = vec![0u8; rows * 2 * 2];
    for (i, chunk) in scales.chunks_exact_mut(2).enumerate() {
        chunk.copy_from_slice(&f32_to_f16(0.25 + 0.05 * i as f32).to_le_bytes());
    }
    // Build a 3-entry dense fixture: one col-parallel, one row-parallel, one replicated.
    let header_bytes = 256u64;
    let mut payload = Vec::new();
    let names = [
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "lm_head.weight",
    ];
    let mut entries = Vec::new();
    for name in names {
        while (header_bytes + payload.len() as u64) % 256 != 0 {
            payload.push(0);
        }
        let codes_off = header_bytes + payload.len() as u64;
        assert_eq!(codes_off % 256, 0);
        payload.extend_from_slice(&codes);
        while (header_bytes + payload.len() as u64) % 256 != 0 {
            payload.push(0);
        }
        let scales_off = header_bytes + payload.len() as u64;
        assert_eq!(scales_off % 256, 0);
        payload.extend_from_slice(&scales);
        entries.push(json!({
            "name": name, "rows": rows, "cols": cols,
            "codes_off": codes_off, "scales_off": scales_off,
            "codes_bytes": codes.len(), "scales_bytes": scales.len(),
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
    assert_eq!(
        emit_dense_replicated(
            &mut writers,
            &dense_path,
            &manifest_path,
            Hy41DenseMode::F16,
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
            Hy41DenseMode::F16,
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
    decode_hq8_rows(&codes, &scales, rows, cols, &mut full).unwrap();
    let f = [
        OnecwFile::open(&out.join("rank0.1cw")).unwrap(),
        OnecwFile::open(&out.join("rank1.1cw")).unwrap(),
    ];
    for (r, file) in f.iter().enumerate() {
        // Column-parallel: q_b rows [r*2, r*2+2).
        let qb = file.tensor("model.layers.0.self_attn.q_b_proj.weight").unwrap();
        assert_eq!(qb.shape, vec![2, 64]);
        let qb_bytes = file.read_tensor_bytes("model.layers.0.self_attn.q_b_proj.weight").unwrap().unwrap();
        let expect_qb = &full[r * 2 * cols * 2..(r * 2 + 2) * cols * 2];
        assert_eq!(qb_bytes, expect_qb);
        // Row-parallel: o_proj columns [r*32, r*32+32).
        let op = file.tensor("model.layers.0.self_attn.o_proj.weight").unwrap();
        assert_eq!(op.shape, vec![4, 32]);
        let op_bytes = file.read_tensor_bytes("model.layers.0.self_attn.o_proj.weight").unwrap().unwrap();
        let mut expect_op = Vec::new();
        for row in 0..rows {
            let off = (row * cols + r * 32) * 2;
            expect_op.extend_from_slice(&full[off..off + 64]);
        }
        assert_eq!(op_bytes, expect_op);
        // Replicated full tensor.
        let lm = file.tensor("lm_head.weight").unwrap();
        assert_eq!(lm.shape, vec![rows as i64, cols as i64]);
        assert!(lm.replicated);
        let lm_bytes = file.read_tensor_bytes("lm_head.weight").unwrap();
        if r == 0 {
            assert_eq!(lm_bytes.unwrap(), full);
        } else {
            assert!(lm_bytes.is_none(), "rank>0 replicated payload should be deduped");
        }
    }
    assert_eq!(f[0].tensor("model.layers.0.self_attn.q_b_proj.weight").unwrap().replicated, false);
}

#[test]
fn rest_filters_omit_vision_and_dfly_only() {
    assert!(is_vision_key("vit.layers.0.attn.q.weight"));
    assert!(is_vision_key("vit.perceive.norm.weight"));
    assert!(!is_vision_key("model.embed_tokens.weight"));
    assert!(is_dfly_key("model.dfly_layers.0.self_attn.q_a_proj.weight"));
    assert!(is_dfly_key("model.dfly_layers.4.mlp.down_proj.weight"));
    assert!(is_dfly_key("model.dfly_mlp"));
    assert!(is_dfly_key("model.mtp_fusion.eh_proj.weight"));
    assert!(is_dfly_key("model.logit_correction.out_proj.weight"));
    assert!(is_dfly_key("model.confidence_head.proj.weight"));
    assert!(!is_dfly_key("model.layers.0.mlp.gate.weight"));
    assert!(!is_dfly_key("model.hc_head.hc_head_fn"));
}

fn synthetic_engram_spec(vocab_size: usize, pad_id: u64) -> Hy41Spec {
    let mut primes_raw = serde_json::Map::new();
    for (idx, lid) in [2usize, 12, 22, 32].into_iter().enumerate() {
        let mut g0 = Vec::new();
        let mut g1 = Vec::new();
        for k in 0..8 {
            g0.push(json!((10 + idx * 3 + k) as u64));
            g1.push(json!((40 + idx * 5 + k) as u64));
        }
        primes_raw.insert(lid.to_string(), json!([g0, g1]));
    }
    Hy41Spec {
        arch: "HYV4FlashForConditionalGeneration".to_string(),
        num_layers: 42,
        hidden_size: 3072,
        vocab_size,
        num_experts: 512,
        moe_intermediate_size: 1536,
        routed_hidden_size: 1536,
        sparse_layers: (1..42).collect(),
        engram_layers_1based: vec![2, 12, 22, 32],
        engram_pad_id: pad_id,
        engram_seed: 0,
        engram_ngram: 3,
        engram_n_head: 8,
        engram_n_embed: 768,
        engram_primes_raw: primes_raw,
        image_token_id: 120_120,
        video_token_id: 120_124,
        dense_file: "dense.hq8".to_string(),
        experts_file: "experts.nvfp4.bin".to_string(),
        engram_file: "engram.int8.bin".to_string(),
        rest_file: "rest.safetensors".to_string(),
        dense_manifest_file: "dense_hq8_manifest.json".to_string(),
        experts_manifest_file: "experts_quantized.json".to_string(),
        engram_manifest_file: "engram_quantized.json".to_string(),
    }
}

#[test]
fn engram_meta_derives_primes_offsets_tables_and_token_map() {
    let tmp = TmpDir::new("engram");
    let spec = synthetic_engram_spec(12, 5);
    let mut tables = Vec::new();
    let mut cum_rows = 0u64;
    let mut layers = Vec::new();
    let mut module_rows = Vec::new();
    for (i, lid1) in [2u64, 12, 22, 32].into_iter().enumerate() {
        let groups = spec.engram_primes_raw[&lid1.to_string()].as_array().unwrap();
        let rows: u64 = groups
            .iter()
            .flat_map(|g| g.as_array().unwrap().iter().map(|p| p.as_u64().unwrap()))
            .sum();
        module_rows.push(rows);
        tables.push(json!({
            "module": i,
            "layer": lid1 - 1,
            "rows": rows,
            "dst_off": cum_rows * 100,
        }));
        cum_rows += rows;
        layers.push(lid1 - 1);
    }
    let engram_manifest = json!({
        "format": "hy41-engram-int8-row-v1",
        "row_bytes": 100,
        "row_dim": 96,
        "rows": cum_rows,
        "bytes": cum_rows * 100,
        "module_order": layers,
        "tables": tables,
    });
    let engram_manifest_path = tmp.path().join("engram_quantized.json");
    fs::write(&engram_manifest_path, serde_json::to_vec(&engram_manifest).unwrap()).unwrap();
    let engram_path = tmp.path().join("engram.int8.bin");
    fs::write(&engram_path, vec![0u8; (cum_rows * 100) as usize]).unwrap();

    let rest_path = tmp.path().join("rest.safetensors");
    let table_vals: Vec<u8> = [0i32, 1, 2, 3, 4, 9, 6, 7]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut tensors = Vec::new();
    for &layer0 in &layers {
        tensors.push((
            format!("model.layers.{layer0}.engram_layer.lookup_table"),
            "I32",
            vec![8usize],
            table_vals.clone(),
        ));
    }
    let tensor_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_safetensors(&rest_path, &tensor_refs);

    let meta = build_engram_meta(tmp.path(), &spec, &engram_path, &engram_manifest_path, &rest_path)
        .unwrap();
    assert_eq!(meta["format"], "hy41-engram-meta-v1");
    assert_eq!(meta["row_bytes"], 100);
    assert_eq!(meta["row_dim"], 96);
    assert_eq!(meta["rows"], cum_rows);
    assert_eq!(meta["bytes"], cum_rows * 100);
    assert_eq!(meta["layers_0based"], json!([1, 11, 21, 31]));
    assert_eq!(meta["layers_1based"], json!([2, 12, 22, 32]));
    assert_eq!(meta["ngram_size"], 3);
    assert_eq!(meta["heads_per_ngram"], 8);
    assert_eq!(meta["n_cols"], 16);
    assert_eq!(meta["pad_id"], 5);
    assert_eq!(meta["pad_compressed_id"], 9);
    assert_eq!(meta["lookup_table_size"], 8);
    assert_eq!(meta["image_token_id"], 120_120);
    assert_eq!(meta["video_token_id"], 120_124);
    assert_eq!(meta["compressed_vocab_size"], 10);
    assert_eq!(meta["vocab_size"], 12);
    assert_eq!(meta["seed"], 0);
    assert_eq!(meta["engram_file_basename"], "engram.int8.bin");
    assert!(meta["file"].as_str().unwrap().ends_with("engram.int8.bin"));
    let mults: Vec<u64> = meta["multipliers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(mults, HY41_ENGRAM_MULTIPLIERS.to_vec());
    let primes = meta["primes"].as_array().unwrap();
    assert_eq!(primes.len(), 4);
    assert_eq!(primes[0].as_array().unwrap().len(), 16);
    assert_eq!(primes[0][0], 10);
    assert_eq!(primes[0][8], 40);
    let offsets = meta["offsets"].as_array().unwrap();
    assert_eq!(offsets[0][0], 0);
    assert_eq!(offsets[0][1], 10);
    assert_eq!(offsets[1][0], module_rows[0]);
    let mrc: Vec<u64> = meta["module_row_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(mrc, module_rows);
    let tables_out = meta["tables"].as_array().unwrap();
    assert_eq!(tables_out[0]["byte_off"], 0);
    assert_eq!(tables_out[1]["byte_off"], module_rows[0] * 100);
    assert_eq!(tables_out[3]["layer"], 31);
    let token_map: Vec<i64> = meta["token_map"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    // Past the 8-entry lookup table every id maps to the compressed pad id (9).
    assert_eq!(token_map, vec![0, 1, 2, 3, 4, 9, 6, 7, 9, 9, 9, 9]);
}

#[test]
fn options_default_is_text_only_and_dedup() {
    let o = Hy41PackOptions::default();
    assert!(o.dedup_replicated);
    assert_eq!(o.dense_mode, Hy41DenseMode::Hq8);
    assert!(!o.include_vision);
    assert!(!o.include_dfly);
    assert!(!o.prepack_qpn2);
    assert_eq!(o.workers, 0);
}

#[test]
fn qpn2_prepacked_header_flag_and_expert_layout_manifest() {
    assert_eq!(experts::expert_layout(false), "nvfp4_raw");
    assert_eq!(experts::expert_layout(true), "nvfp4_qpn2");
    let tmp = TmpDir::new("qpn2_flag");
    for prepack in [false, true] {
        let path = tmp.path().join(format!("qpn2_{prepack}.1cw"));
        let layout = experts::expert_layout(prepack);
        let mut w = OnecwWriter::create(&path, 0, 1, 1, 1, "test", false, prepack).unwrap();
        let codes = vec![0u8; 64];
        w.add_tensor(
            "model.layers.1.mlp.experts.w13.weight_packed",
            Some(&codes),
            "nvfp4_e2m1",
            layout,
            vec![1, 2, 32],
            codes.len() as u64,
            false,
            1.0,
            false,
        )
        .unwrap();
        w.add_tensor(
            "model.layers.1.mlp.experts.w13.weight_scale",
            Some(&codes[..8]),
            "fp8_e4m3",
            layout,
            vec![1, 2, 4],
            8,
            false,
            1.0,
            false,
        )
        .unwrap();
        let stats = w.finish().unwrap();
        assert_eq!(stats.tensor_count, 2);
        let f = OnecwFile::open(&path).unwrap();
        let has_flag = f.header().flags & ONECW_FLAG_QPN2_PREPACKED != 0;
        assert_eq!(has_flag, prepack, "qpn2_prepacked header flag");
        let t = f
            .tensor("model.layers.1.mlp.experts.w13.weight_packed")
            .unwrap();
        assert_eq!(t.layout, layout);
        let parsed = t.parse_layout().unwrap();
        let expected = if prepack {
            onecat_ops::OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
        } else {
            onecat_ops::OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
        };
        assert_eq!(parsed, expected);
        let s = f
            .tensor("model.layers.1.mlp.experts.w13.weight_scale")
            .unwrap();
        assert_eq!(s.parse_layout().unwrap(), expected);
    }
}

#[test]
fn dfly_emission_shards_rows_cols_and_converts_f32_tensors() {
    use super::dfly::{emit_dfly_replicated, emit_dfly_sharded};
    use crate::gguf_dequant::f16_to_f32;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }
    fn matrix(n: usize, k: usize, row_scale: f32) -> (Vec<usize>, Vec<u8>) {
        let mut vals = Vec::with_capacity(n * k);
        for r in 0..n {
            for c in 0..k {
                vals.push(r as f32 * row_scale + c as f32);
            }
        }
        (vec![n, k], bf16_bytes(&vals))
    }
    fn read_f16_vals(raw: &[u8]) -> Vec<f32> {
        raw.chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    }

    let tmp = TmpDir::new("dfly_emit");
    let rest = tmp.path().join("rest.safetensors");
    let (sh_qb, qb) = matrix(8, 4, 10.0);
    let (sh_o, o) = matrix(4, 8, 10.0);
    let (sh_gate, gate) = matrix(8, 4, 10.0);
    let (sh_down, down) = matrix(4, 8, 10.0);
    let sink_t = (vec![32usize], bf16_bytes(&(0..32).map(|i| i as f32).collect::<Vec<_>>()));
    let scale_vals = [0.25f32, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75];
    let slot_scale_t = (vec![7usize], bf16_bytes(&scale_vals));
    let final_norm_t = (vec![4usize], bf16_bytes(&[1.0, 2.0, 3.0, 4.0]));
    write_safetensors(
        &rest,
        &[
            ("model.dfly_layers.0.self_attn.q_b_proj.weight", "BF16", sh_qb, qb),
            ("model.dfly_layers.0.self_attn.o_proj.weight", "BF16", sh_o, o),
            ("model.dfly_layers.0.mlp.gate_proj.weight", "BF16", sh_gate, gate),
            ("model.dfly_layers.0.mlp.down_proj.weight", "BF16", sh_down, down),
            (
                "model.dfly_layers.0.self_attn.learnable_sink_param",
                "BF16",
                sink_t.0,
                sink_t.1,
            ),
            (
                "model.dfly_layers.logit_correction.slot_scale",
                "BF16",
                slot_scale_t.0,
                slot_scale_t.1,
            ),
            ("model.dfly_layers.final_norm.weight", "BF16", final_norm_t.0, final_norm_t.1),
        ],
    );
    let tp = 4usize;
    let out = tmp.path().join("pack");
    fs::create_dir_all(&out).unwrap();
    let mut writers: Vec<OnecwWriter> = (0..tp)
        .map(|r| {
            OnecwWriter::create(
                out.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                "HYV4FlashForConditionalGeneration",
                true,
                false,
            )
            .unwrap()
        })
        .collect();
    let replicated = emit_dfly_replicated(&mut writers, &rest).unwrap();
    assert_eq!(replicated, 3, "sink + slot_scale + final_norm are replicated");
    for w in &mut writers {
        w.finish_replicated_phase().unwrap();
    }
    let sharded = emit_dfly_sharded(&mut writers, &rest, tp).unwrap();
    assert_eq!(sharded, 4, "q_b/gate rows + o/down cols are sharded");
    for w in writers {
        w.finish().unwrap();
    }

    let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out.join("rank1.1cw")).unwrap();
    // Row shard: [8,4] -> [2,4] per rank; rank0 rows 0..2, rank1 rows 2..4.
    let qb0 = f0.tensor("model.dfly_layers.0.self_attn.q_b_proj.weight").unwrap();
    assert_eq!(qb0.shape, vec![2, 4]);
    assert_eq!(qb0.dtype, "fp16");
    assert!(!qb0.replicated);
    assert_eq!(
        read_f16_vals(&f0.read_tensor_bytes("model.dfly_layers.0.self_attn.q_b_proj.weight").unwrap().unwrap()),
        vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]
    );
    assert_eq!(
        read_f16_vals(&f1.read_tensor_bytes("model.dfly_layers.0.self_attn.q_b_proj.weight").unwrap().unwrap()),
        vec![20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0, 33.0]
    );
    // Col shard: [4,8] -> [4,2]; rank0 cols 0..2, rank1 cols 2..4 of each row.
    let o0 = f0.tensor("model.dfly_layers.0.self_attn.o_proj.weight").unwrap();
    assert_eq!(o0.shape, vec![4, 2]);
    assert_eq!(
        read_f16_vals(&f0.read_tensor_bytes("model.dfly_layers.0.self_attn.o_proj.weight").unwrap().unwrap()),
        vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0]
    );
    assert_eq!(
        read_f16_vals(&f1.read_tensor_bytes("model.dfly_layers.0.self_attn.o_proj.weight").unwrap().unwrap()),
        vec![2.0, 3.0, 12.0, 13.0, 22.0, 23.0, 32.0, 33.0]
    );
    // Replicated phase: BF16 -> F32 sink (32 elems) and slot_scale (7 elems).
    let sink = f0
        .tensor("model.dfly_layers.0.self_attn.learnable_sink_param")
        .unwrap();
    assert_eq!(sink.shape, vec![32]);
    assert_eq!(sink.dtype, "fp32");
    assert!(sink.replicated);
    let slot = f0.tensor("model.dfly_layers.logit_correction.slot_scale").unwrap();
    assert_eq!(slot.shape, vec![7]);
    assert_eq!(slot.dtype, "fp32");
    assert!(slot.replicated);
    // Replicated phase omits payload bytes on ranks > 0 (dedup), while the manifest still
    // reserves them so the arena layout matches rank 0.
    assert_eq!(f1.tensor("model.dfly_layers.final_norm.weight").unwrap().shape, vec![4]);
    assert!(f1.tensor("model.dfly_layers.final_norm.weight").unwrap().replicated);
    assert_eq!(f0.manifest().arena_bytes, f1.manifest().arena_bytes);
}
