// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Ignored real-pack contract driver for the Hy4.1-flash hybrid packer
// (native HQ8 dense, F16 fallback, QPN2 expert prepack, combined modes).

use std::fs::{self, File};
use std::path::Path;

use serde_json::{Value, json};

use super::experts::{EXPERT_DIM, EXPERT_MATRIX_BYTES, EXPERT_SLOT_BYTES, expert_layout};
use super::experts_tests::{decode_ggml_matrix, decode_planar_matrix, qpn2_unpack};
use super::{Hy41DenseMode, Hy41PackOptions};
use crate::format::{
    ONECW_FLAG_HQ8_DENSE, ONECW_FLAG_QPN2_PREPACKED, ONECW_FLAG_REPLICATED_OMITTED,
};
use crate::onecw_writer::OnecwFile;

/// Manual end-to-end pack driver against the real read-only hybrid pack.
/// Run with:
///   ONECAT_HY41_MODEL=/path/to/hybrid ONECAT_HY41_OUT=/path/to/pack-tp4 \
///   cargo test -p onecat-weights pack_real_hy41 -- --ignored --nocapture
#[test]
#[ignore = "manual full-pack driver; set ONECAT_HY41_MODEL and ONECAT_HY41_OUT"]
fn pack_real_hy41_hybrid_to_onecw_and_verify_contract() {
    let model = std::env::var("ONECAT_HY41_MODEL")
        .expect("set ONECAT_HY41_MODEL to the hybrid pack directory");
    let out = std::env::var("ONECAT_HY41_OUT").expect("set ONECAT_HY41_OUT to the output dir");
    let tp: usize = std::env::var("ONECAT_HY41_TP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let workers: usize = std::env::var("ONECAT_HY41_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let prepack_qpn2 = matches!(
        std::env::var("ONECAT_HY41_QPN2").as_deref(),
        Ok("1" | "true" | "yes")
    );
    let dense_mode = match std::env::var("ONECAT_HY41_DENSE").as_deref() {
        Ok("f16") | Ok("F16") => Hy41DenseMode::F16,
        _ => Hy41DenseMode::Hq8,
    };
    let hq8 = dense_mode == Hy41DenseMode::Hq8;
    let include_vision = std::env::var("ONECAT_HY41_INCLUDE_VISION")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
    let opts = Hy41PackOptions {
        dedup_replicated: true,
        dense_mode,
        include_vision,
        include_dfly: false,
        prepack_qpn2,
        workers,
    };
    let summary = super::pack_hy41_hybrid_to_onecw(
        Path::new(&model),
        Path::new(&out),
        tp,
        &opts,
    )
    .unwrap();
    println!(
        "packed arch={} tp={} disk={:.2}GB arena={:.2}GB replicated={:.2}GB elapsed={:.1}s",
        summary.model_arch,
        summary.tp_size,
        summary.total_disk_bytes as f64 / 1e9,
        summary.arena_bytes as f64 / 1e9,
        summary.replicated_bytes as f64 / 1e9,
        summary.elapsed_s
    );
    assert_eq!(summary.tp_size, tp);
    assert!(!summary.has_mtp && !summary.has_dflash2);

    let out_dir = Path::new(&out);
    let meta: Value =
        serde_json::from_slice(&fs::read(out_dir.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(meta["dense_entries"], 517);
    assert_eq!(meta["dense_replicated"], 223);
    assert_eq!(meta["dense_sharded"], 294);
    assert_eq!(meta["dense_mode"], dense_mode.as_str());
    assert_eq!(
        meta["dense_layout"],
        if hq8 { "hq8_wht32" } else { "fp16_row_major" }
    );
    assert_eq!(
        meta["pack_format"],
        if hq8 {
            "hy41_m2_hq8_v1"
        } else {
            "hy41_m1_text_only_v1"
        }
    );
    if include_vision {
        assert_eq!(meta["rest_emitted"], 833 + 441);
        assert_eq!(meta["omitted_vision"], 0);
        assert_eq!(meta["has_vision"], true);
    } else {
        assert_eq!(meta["rest_emitted"], 833);
        assert_eq!(meta["omitted_vision"], 441);
    }
    assert_eq!(meta["omitted_dfly"], 91);
    assert_eq!(meta["expert_layers"], 41);
    assert_eq!(meta["expert_tensors_per_rank"], 287);
    assert_eq!(meta["prepack_qpn2"], json!(prepack_qpn2));
    assert_eq!(meta["qpn2_prepacked"], json!(prepack_qpn2));
    assert_eq!(
        meta["expert_layout"],
        json!(if prepack_qpn2 {
            "nvfp4_qpn2"
        } else {
            "nvfp4_raw"
        })
    );
    assert!(out_dir.join("config.json").is_file());
    assert!(out_dir.join("tokenizer.json").is_file());
    assert!(out_dir.join("chat_template.jinja").is_file());

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
    assert_ne!(f0.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_eq!(
        f0.header().flags & ONECW_FLAG_QPN2_PREPACKED != 0,
        prepack_qpn2,
        "rank0 qpn2_prepacked header flag"
    );
    assert_eq!(
        f1.header().flags & ONECW_FLAG_QPN2_PREPACKED != 0,
        prepack_qpn2,
        "rank1 qpn2_prepacked header flag"
    );
    let expected_layout = expert_layout(prepack_qpn2);
    // 223 dense replicated + 833 rest replicated (+441 vit.* with vision) + 294 dense
    // sharded + 41*7 expert tensors (native HQ8 adds one FP16 scale tensor per dense entry:
    // +517 -> 2154).
    let expected_tensors =
        (if hq8 { 2154 } else { 1637 }) + (if include_vision { 441 } else { 0 });
    assert_eq!(f0.manifest().tensors.len(), expected_tensors);
    assert_eq!(f1.manifest().tensors.len(), expected_tensors);
    assert_eq!(
        f0.header().flags & ONECW_FLAG_HQ8_DENSE != 0,
        hq8,
        "rank0 HQ8 header flag"
    );
    assert_eq!(
        f1.header().flags & ONECW_FLAG_HQ8_DENSE != 0,
        hq8,
        "rank1 HQ8 header flag"
    );
    if hq8 {
        let lm = f0.tensor("lm_head.weight").unwrap();
        assert_eq!(lm.dtype, "hq8");
        assert_eq!(lm.layout, "hq8_wht32");
        assert_eq!(lm.shape, vec![120832, 3072]);
        assert_eq!(lm.nbytes, 120832 * 3072);
        assert!(lm.replicated);
        let lms = f0.tensor("lm_head.hq8_scales").unwrap();
        assert_eq!(lms.dtype, "fp16");
        assert_eq!(lms.layout, "row_major");
        assert_eq!(lms.shape, vec![120832, 96]);
        assert_eq!(lms.nbytes, 120832 * 96 * 2);
        assert!(lms.replicated);
        assert!(
            f1.read_tensor_bytes("lm_head.hq8_scales")
                .unwrap()
                .is_none()
        );
        let qb = f0
            .tensor("model.layers.0.self_attn.q_b_proj.weight")
            .unwrap();
        assert_eq!(qb.dtype, "hq8");
        assert_eq!(qb.layout, "hq8_wht32");
        let qbs = f0
            .tensor("model.layers.0.self_attn.q_b_proj.hq8_scales")
            .unwrap();
        assert_eq!(qbs.dtype, "fp16");
        assert_eq!(qbs.shape, vec![2048, 32]);
        let os = f0
            .tensor("model.layers.0.self_attn.o_proj.hq8_scales")
            .unwrap();
        assert_eq!(os.shape, vec![3072, 64]);
        // Byte spot check against the source dense.hq8 payload (no requantization):
        // column-parallel q_b (rank0 rows) and row-parallel o_proj (rank0 column blocks).
        let src_manifest: Value = serde_json::from_slice(
            &fs::read(Path::new(&model).join("dense_hq8_manifest.json")).unwrap(),
        )
        .unwrap();
        let entries = src_manifest["entries"].as_array().unwrap();
        {
            use std::os::unix::fs::FileExt;
            let dense_file = File::open(Path::new(&model).join("dense.hq8")).unwrap();
            let find =
                |name: &str| -> &Value { entries.iter().find(|e| e["name"] == name).unwrap() };
            let qb_e = find("model.layers.0.self_attn.q_b_proj.weight");
            let qb_rows = qb_e["rows"].as_u64().unwrap() as usize;
            let qb_cols = qb_e["cols"].as_u64().unwrap() as usize;
            let qb_rows_local = qb_rows / tp;
            let mut c = vec![0u8; qb_rows_local * qb_cols];
            let mut s = vec![0u8; qb_rows_local * (qb_cols / 32) * 2];
            dense_file
                .read_exact_at(&mut c, qb_e["codes_off"].as_u64().unwrap())
                .unwrap();
            dense_file
                .read_exact_at(&mut s, qb_e["scales_off"].as_u64().unwrap())
                .unwrap();
            assert_eq!(
                f0.read_tensor_bytes("model.layers.0.self_attn.q_b_proj.weight")
                    .unwrap()
                    .unwrap(),
                c,
                "rank0 q_b codes must equal source dense.hq8 payload"
            );
            assert_eq!(
                f0.read_tensor_bytes("model.layers.0.self_attn.q_b_proj.hq8_scales")
                    .unwrap()
                    .unwrap(),
                s,
                "rank0 q_b scales must equal source dense.hq8 payload"
            );
            let o_e = find("model.layers.0.self_attn.o_proj.weight");
            let o_rows = o_e["rows"].as_u64().unwrap() as usize;
            let o_cols = o_e["cols"].as_u64().unwrap() as usize;
            let o_nb = o_cols / 32;
            let blocks_local = o_nb / tp;
            let mut src_c = vec![0u8; o_rows * o_cols];
            let mut src_s = vec![0u8; o_rows * o_nb * 2];
            dense_file
                .read_exact_at(&mut src_c, o_e["codes_off"].as_u64().unwrap())
                .unwrap();
            dense_file
                .read_exact_at(&mut src_s, o_e["scales_off"].as_u64().unwrap())
                .unwrap();
            let (fc, fs) =
                super::hq8::slice_hq8_blocks(&src_c, &src_s, o_rows, o_cols, 0, blocks_local)
                    .unwrap();
            assert_eq!(
                f0.read_tensor_bytes("model.layers.0.self_attn.o_proj.weight")
                    .unwrap()
                    .unwrap(),
                fc,
                "rank0 o_proj codes must equal source block slice"
            );
            assert_eq!(
                f0.read_tensor_bytes("model.layers.0.self_attn.o_proj.hq8_scales")
                    .unwrap()
                    .unwrap(),
                fs,
                "rank0 o_proj scales must equal source block slice"
            );
        }
    } else {
        assert_eq!(f0.tensor("lm_head.weight").unwrap().dtype, "fp16");
        assert!(f0.tensor("lm_head.hq8_scales").is_none());
    }
    if include_vision {
        let vit = f0.tensor("vit.embeddings.patch_embedding.weight").unwrap();
        assert_eq!(vit.dtype, "fp16");
        assert_eq!(vit.shape, vec![1152, 3, 16, 16]);
        assert!(f0.tensor("vit.perceive.image_newline").is_some());
    } else {
        assert!(f0.tensor("vit.embeddings.patch_embedding.weight").is_none());
    }
    assert!(f0.tensor("model.dfly_layers.0.self_attn.q_a_proj.weight").is_none());
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![120832, 3072]);
    assert!(f0.tensor("lm_head.weight").unwrap().replicated);
    assert_eq!(
        f0.tensor("model.layers.0.self_attn.q_b_proj.weight").unwrap().shape,
        vec![2048, 1024]
    );
    assert_eq!(
        f0.tensor("model.layers.0.self_attn.kv_b_proj.weight").unwrap().shape,
        vec![3584, 512]
    );
    assert_eq!(
        f0.tensor("model.layers.0.self_attn.o_proj.weight").unwrap().shape,
        vec![3072, 2048]
    );
    assert_eq!(
        f0.tensor("model.layers.0.mlp.down_proj.weight").unwrap().shape,
        vec![3072, 3456]
    );
    assert_eq!(
        f0.tensor("model.layers.1.mlp.shared_experts.gate_proj.weight").unwrap().shape,
        vec![384, 3072]
    );
    assert_eq!(
        f0.tensor("model.layers.1.mlp.shared_experts.down_proj.weight").unwrap().shape,
        vec![3072, 384]
    );
    assert_eq!(
        f0.tensor("model.layers.0.self_attn.q_a_proj.weight").unwrap().shape,
        vec![1024, 3072]
    );
    assert!(f0.tensor("model.layers.0.self_attn.q_a_proj.weight").unwrap().replicated);
    assert_eq!(
        f0.tensor("model.layers.1.engram_layer.lookup_table").unwrap().dtype,
        "int32"
    );
    assert!(f1.tensor("model.embed_tokens.weight").unwrap().replicated);
    assert!(f1.read_tensor_bytes("model.embed_tokens.weight").unwrap().is_none());
    assert!(f1.read_tensor_bytes("lm_head.weight").unwrap().is_none());
    for (name, shape) in [
        (
            "model.layers.1.mlp.experts.w13.weight_packed",
            vec![512, 768, 768],
        ),
        (
            "model.layers.1.mlp.experts.w13.weight_scale",
            vec![512, 768, 96],
        ),
        (
            "model.layers.1.mlp.experts.w13.weight_scale_2",
            vec![512],
        ),
        (
            "model.layers.1.mlp.experts.w13.weight_scale_2_up",
            vec![512],
        ),
        (
            "model.layers.1.mlp.experts.w2.weight_packed",
            vec![512, 1536, 192],
        ),
        (
            "model.layers.1.mlp.experts.w2.weight_scale",
            vec![512, 1536, 24],
        ),
        (
            "model.layers.1.mlp.experts.w2.weight_scale_2",
            vec![512],
        ),
    ] {
        let t = f0.tensor(name).unwrap();
        assert_eq!(t.shape, shape, "{name}");
        assert!(!t.replicated, "{name}");
        let expect = if name.ends_with("weight_scale_2") || name.ends_with("weight_scale_2_up") {
            "row_major"
        } else {
            expected_layout
        };
        assert_eq!(t.layout, expect, "{name} layout");
        let t1 = f1.tensor(name).unwrap();
        assert_eq!(t1.layout, expect, "{name} rank1 layout");
    }
    assert_eq!(
        f0.tensor("model.layers.41.mlp.experts.w2.weight_packed").unwrap().shape,
        vec![512, 1536, 192]
    );
    assert_eq!(
        f1.read_tensor_bytes("model.layers.1.mlp.experts.w2.weight_packed").unwrap().unwrap().len(),
        512 * 1536 * 192
    );

    let engram: Value =
        serde_json::from_slice(&fs::read(out_dir.join("hy41_engram_meta.json")).unwrap()).unwrap();
    assert_eq!(engram["layers_0based"], json!([1, 11, 21, 31]));
    assert_eq!(engram["multipliers"].as_array().unwrap().len(), 12);
    assert_eq!(engram["primes"].as_array().unwrap().len(), 4);
    assert_eq!(engram["primes"][0].as_array().unwrap().len(), 16);
    assert_eq!(engram["token_map"].as_array().unwrap().len(), 120832);
    assert_eq!(engram["pad_id"], 120002);
    assert_eq!(engram["pad_compressed_id"], 91804);
    assert_eq!(engram["rows"], 660006416);

    // Validate QPN2/RAW expert tensors against source slots: full gate/up/down matrices for
    // layer 1 experts [0, 17, 255, 511] must be bit-exact with the separate gate/up/down scales.
    let experts_path = Path::new(&model).join("experts.nvfp4.bin");
    {
        use std::os::unix::fs::FileExt;
        let f = File::open(&experts_path).unwrap();
        let sample_experts = [0usize, 17, 255, 511];
        let mut sources = Vec::new();
        for &e in &sample_experts {
            let mut slot = vec![0u8; EXPERT_SLOT_BYTES];
            f.read_exact_at(&mut slot, (e * EXPERT_SLOT_BYTES) as u64).unwrap();
            let tail = 3 * EXPERT_MATRIX_BYTES;
            let sg = f32::from_le_bytes(slot[tail..tail + 4].try_into().unwrap());
            let su = f32::from_le_bytes(slot[tail + 4..tail + 8].try_into().unwrap());
            let sd = f32::from_le_bytes(slot[tail + 8..tail + 12].try_into().unwrap());
            let gate = decode_ggml_matrix(&slot[0..EXPERT_MATRIX_BYTES], EXPERT_DIM, EXPERT_DIM, sg);
            let up = decode_ggml_matrix(
                &slot[EXPERT_MATRIX_BYTES..2 * EXPERT_MATRIX_BYTES],
                EXPERT_DIM,
                EXPERT_DIM,
                su,
            );
            let down = decode_ggml_matrix(
                &slot[2 * EXPERT_MATRIX_BYTES..3 * EXPERT_MATRIX_BYTES],
                EXPERT_DIM,
                EXPERT_DIM,
                sd,
            );
            sources.push((e, sg, su, sd, gate, up, down));
        }
        let inter_local = EXPERT_DIM / tp;
        let w13_rows = 2 * inter_local;
        let w13_c_len = w13_rows * (EXPERT_DIM / 2);
        let w13_s_len = w13_rows * (EXPERT_DIM / 16);
        let w2_c_len = EXPERT_DIM * (inter_local / 2);
        let w2_s_len = EXPERT_DIM * (inter_local / 16);
        let mut checked_matrices = 0usize;
        for rank in 0..tp {
            let fr = OnecwFile::open(&out_dir.join(format!("rank{rank}.1cw"))).unwrap();
            let w13_c_all = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w13.weight_packed")
                .unwrap()
                .unwrap();
            let w13_s_all = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w13.weight_scale")
                .unwrap()
                .unwrap();
            let w2_c_all = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w2.weight_packed")
                .unwrap()
                .unwrap();
            let w2_s_all = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w2.weight_scale")
                .unwrap()
                .unwrap();
            let w13_gate_g = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w13.weight_scale_2")
                .unwrap()
                .unwrap();
            let w13_up_g = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w13.weight_scale_2_up")
                .unwrap()
                .unwrap();
            let w2_g = fr
                .read_tensor_bytes("model.layers.1.mlp.experts.w2.weight_scale_2")
                .unwrap()
                .unwrap();
            for (e, sg, su, sd, gate_src, up_src, dn_src) in &sources {
                let e = *e;
                let packed_sg = f32::from_le_bytes(w13_gate_g[e * 4..e * 4 + 4].try_into().unwrap());
                let packed_su = f32::from_le_bytes(w13_up_g[e * 4..e * 4 + 4].try_into().unwrap());
                let packed_sd = f32::from_le_bytes(w2_g[e * 4..e * 4 + 4].try_into().unwrap());
                assert_eq!(packed_sg.to_bits(), sg.to_bits(), "gate scale e={e} rank={rank}");
                assert_eq!(packed_su.to_bits(), su.to_bits(), "up scale e={e} rank={rank}");
                assert_eq!(packed_sd.to_bits(), sd.to_bits(), "down scale e={e} rank={rank}");
                let e13c = &w13_c_all[e * w13_c_len..(e + 1) * w13_c_len];
                let e13s = &w13_s_all[e * w13_s_len..(e + 1) * w13_s_len];
                let e2c = &w2_c_all[e * w2_c_len..(e + 1) * w2_c_len];
                let e2s = &w2_s_all[e * w2_s_len..(e + 1) * w2_s_len];
                let (raw13c, raw13s, raw2c, raw2s) = if prepack_qpn2 {
                    let (c, s) = qpn2_unpack(e13c, e13s, w13_rows, EXPERT_DIM);
                    let (c2, s2) = qpn2_unpack(e2c, e2s, EXPERT_DIM, inter_local);
                    (c, s, c2, s2)
                } else {
                    (e13c.to_vec(), e13s.to_vec(), e2c.to_vec(), e2s.to_vec())
                };
                // Gate rows [0..inter_local), then up rows [inter_local..2*inter_local).
                let k_half = EXPERT_DIM / 2;
                let k_groups = EXPERT_DIM / 16;
                let gate_actual = decode_planar_matrix(
                    &raw13c[0..inter_local * k_half],
                    &raw13s[0..inter_local * k_groups],
                    inter_local,
                    EXPERT_DIM,
                    packed_sg,
                );
                let gate_expected = &gate_src[rank * inter_local * EXPERT_DIM
                    ..(rank + 1) * inter_local * EXPERT_DIM];
                assert_eq!(gate_actual.len(), gate_expected.len());
                for (i, (a, b)) in gate_actual.iter().zip(gate_expected.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "gate e={e} rank={rank} idx={i}");
                }
                let up_actual = decode_planar_matrix(
                    &raw13c[inter_local * k_half..2 * inter_local * k_half],
                    &raw13s[inter_local * k_groups..2 * inter_local * k_groups],
                    inter_local,
                    EXPERT_DIM,
                    packed_su,
                );
                let up_expected = &up_src[rank * inter_local * EXPERT_DIM
                    ..(rank + 1) * inter_local * EXPERT_DIM];
                for (i, (a, b)) in up_actual.iter().zip(up_expected.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "up e={e} rank={rank} idx={i}");
                }
                // Down: rows=EXPERT_DIM, cols=inter_local; rank owns cols [rank*inter_local..).
                let down_actual = decode_planar_matrix(
                    &raw2c,
                    &raw2s,
                    EXPERT_DIM,
                    inter_local,
                    packed_sd,
                );
                let mut down_expected = Vec::with_capacity(EXPERT_DIM * inter_local);
                for row in 0..EXPERT_DIM {
                    let base = row * EXPERT_DIM + rank * inter_local;
                    down_expected.extend_from_slice(&dn_src[base..base + inter_local]);
                }
                for (i, (a, b)) in down_actual.iter().zip(down_expected.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "down e={e} rank={rank} idx={i}");
                }
                checked_matrices += 3;
            }
        }
        assert_eq!(checked_matrices, 4 * tp * 3);
        println!(
            "experts: {} full matrices (4 experts x {tp} ranks x 3) bit-exact with separate gate/up/down scales (layout={})",
            checked_matrices, expected_layout
        );
    }
}
/// Manual mini-pack driver: writes a 1-rank `.1cw` containing only the 441 `vit.*` tensors
/// (FP16) from `ONECAT_HY41_MODEL/rest.safetensors` into `ONECAT_HY41_OUT/rank0.1cw`.
/// Used by the vision encoder GPU parity test without loading the full 26 GB arena.
///   ONECAT_HY41_MODEL=/path/hybrid ONECAT_HY41_OUT=/path/vision-mini-pack \
///   cargo test -p onecat-weights pack_vision_only_mini_pack -- --ignored --nocapture
#[test]
#[ignore = "manual: write a vit.*-only 1-rank .1cw for vision encoder parity"]
fn pack_vision_only_mini_pack() {
    use crate::safetensors::bf16_to_fp16_vec;
    use crate::st_reader::{RawSafetensorsStore, RawStDtype};
    use crate::stream_writer::StreamingOnecwWriter;

    let model = std::env::var("ONECAT_HY41_MODEL").expect("ONECAT_HY41_MODEL");
    let out_dir = std::env::var("ONECAT_HY41_OUT").expect("ONECAT_HY41_OUT");
    let rest_path = Path::new(&model).join("rest.safetensors");
    let out_dir = Path::new(&out_dir);
    fs::create_dir_all(out_dir).unwrap();
    let store = RawSafetensorsStore::open(&rest_path).unwrap();
    let mut w = StreamingOnecwWriter::create(
        out_dir.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        0,
        None,
        None,
        "HYV4FlashForConditionalGeneration",
        false,
    )
    .unwrap();
    let mut n = 0usize;
    for key in store.keys() {
        if !key.starts_with("vit.") {
            continue;
        }
        let meta = store.meta(key).unwrap();
        let raw = store.read_tensor(key).unwrap();
        let (bytes, dtype) = match meta.dtype {
            RawStDtype::Bf16 => (bf16_to_fp16_vec(&raw).unwrap(), "fp16"),
            RawStDtype::F16 => (raw, "fp16"),
            RawStDtype::F32 => (raw, "fp32"),
            other => panic!("unsupported vit dtype {other:?} for {key}"),
        };
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        let nbytes = bytes.len() as u64;
        w.add_tensor(key.to_string(), Some(&bytes), dtype, "row_major", shape, nbytes, true, 1.0, false)
            .unwrap();
        n += 1;
    }
    w.finish_replicated_phase().unwrap();
    let stats = w.finish().unwrap();
    println!(
        "mini vision pack: {n} tensors, arena={:.3} MB, file={:.3} MB",
        stats.arena_bytes as f64 / 1e6,
        stats.file_bytes as f64 / 1e6
    );
    assert_eq!(n, 441);
}
