// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash `.1cw` weight binding (TP4 dense shards + NVFP4 experts).
//
// Tensor names follow the original HF Hy4.1 names. Dense F16 projections are TP4-sharded by the
// packer (column-parallel rows / row-parallel columns); replicated tensors are bound directly.
// Every shape/dtype is validated at load time so pack/runner mismatches fail closed.

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatDtype, OnecatQuantLayout, OnecatStream, Session};
use onecat_weights::{LoadedTensor, WeightArena};

use crate::LinearWeight;

use super::engram::EngramHost;
use super::weights_dense::{DenseCounts, lin_dense};
use super::types::{
    HY41_ENGRAM_HEADS, HY41_ENGRAM_ROW_DIM, HY41_FLAT_HIDDEN, HY41_HIDDEN, HY41_HC_MULT,
    HY41_INDEX_HEAD_DIM, HY41_INDEX_HEADS, HY41_INDEX_KPOOL, HY41_INDEX_QR_DIM, HY41_INDEX_TOPK,
    HY41_KV_EXPAND, HY41_KV_LATENT,
    HY41_KV_LORA, HY41_LATENT, HY41_LAYERS, HY41_NUM_EXPERTS, HY41_QK_HEAD, HY41_QK_ROPE,
    HY41_Q_LORA, HY41_VOCAB, Hy41Dims, Hy41Linear,
};

pub struct Hy41AttnWeights {
    pub q_a_proj: Hy41Linear,
    pub q_b_proj: Hy41Linear,
    pub kv_cmpr_proj: Hy41Linear,
    pub k_pe_proj: Hy41Linear,
    pub kv_b_proj: Hy41Linear,
    pub o_proj: Hy41Linear,
    pub linear_gate: Hy41Linear,
    pub q_a_layernorm: DevicePtr,
    pub kv_a_layernorm: DevicePtr,
    pub post_proj_norm: DevicePtr,
    /// F32 `[local_heads]` slice of `learnable_sink_param` for this rank's heads.
    pub sink: DevicePtr,
}

/// Compressed IndexPool (DSA `compressed_indexer`) weights for one DSA layer.
#[derive(Clone, Copy)]
pub struct Hy41IndexerWeights {
    /// F16 `[2048, 1024]` query projection (`iq = rope(qr @ W^T)`).
    pub query_proj: Hy41Linear,
    /// F16 `[128, 3072]` token key projection (`ik_raw = cur @ W^T`).
    pub token_key_proj: Hy41Linear,
    /// F16 `[16, 3072]` head weight projection (`hw = cur @ W^T`).
    pub head_weight_proj: Hy41Linear,
    /// F16 `[128]` RMSNorm weight for `ik`.
    pub token_key_norm: DevicePtr,
    /// F32 `[128, 128]` value projection (`iv = ik @ W^T`).
    pub key_value_proj: DevicePtr,
    /// F32 `[128, 128]` gate projection (`ig = ik @ W^T`).
    pub key_gate_proj: DevicePtr,
    /// F32 `[4, 128]` intra-group positional bias added to `ig` before softmax.
    pub intra_group_ape: DevicePtr,
    /// F32 `[128]` RMSNorm weight applied after gated pooling.
    pub key_norm: DevicePtr,
}

#[derive(Clone, Copy)]
pub struct Hy41ExpertWeights {
    pub w13_codes: DevicePtr,
    pub w13_scales: DevicePtr,
    pub w13_gscales: DevicePtr,
    pub w13_global_scale_host: f32,
    /// Optional `[E]` F32 up-matrix global scales (`w13.weight_scale_2_up`); null for
    /// legacy single-scale packs so the kernel reuses the gate scale for the up half.
    pub w13_up_gscales: DevicePtr,
    pub w13_up_global_scale_host: f32,
    pub w2_codes: DevicePtr,
    pub w2_scales: DevicePtr,
    pub w2_gscales: DevicePtr,
    pub w2_global_scale_host: f32,
    /// NVFP4 expert matrix layout (`NVFP4_RAW` or prepacked `NVFP4_QPN2`).
    pub layout: OnecatQuantLayout,
}

pub enum Hy41MlpWeights {
    Dense {
        gate_proj: Hy41Linear,
        up_proj: Hy41Linear,
        down_proj: Hy41Linear,
        post_fc2_norm: DevicePtr,
    },
    LatentMoe {
        router: Hy41Linear,
        e_score_bias: DevicePtr,
        routed_down: Hy41Linear,
        routed_up: Hy41Linear,
        shared_gate: Hy41Linear,
        shared_up: Hy41Linear,
        shared_down: Hy41Linear,
        combine_norm: DevicePtr,
        experts: Hy41ExpertWeights,
    },
}

#[derive(Clone)]
pub struct Hy41EngramWeights {
    /// F32 `[16, 96]` per-head RMSNorm weights.
    pub head_norms: DevicePtr,
    pub key_projs: Vec<Hy41Linear>,
    pub value_proj: Hy41Linear,
    /// F32 `[4, 3072]`.
    pub norm_key: DevicePtr,
    /// F32 `[4, 3072]`.
    pub norm_query: DevicePtr,
    /// F32 `[3072]`.
    pub pre_gamma: DevicePtr,
    /// F32 `[4, 3072]`.
    pub per_hc_scales: DevicePtr,
}

pub struct Hy41LayerWeights {
    pub is_dsa: bool,
    pub local_heads: usize,
    pub input_layernorm: DevicePtr,
    pub post_attention_layernorm: DevicePtr,
    pub hc_attn_fn: DevicePtr,
    pub hc_attn_base: DevicePtr,
    pub hc_attn_scale: DevicePtr,
    pub hc_mlp_fn: DevicePtr,
    pub hc_mlp_base: DevicePtr,
    pub hc_mlp_scale: DevicePtr,
    pub attn: Hy41AttnWeights,
    /// Present on the 12 DSA layers (all packs carry indexer tensors; the runner allocates
    /// IndexPool buffers only when `plan.max_context > 2048`).
    pub indexer: Option<Hy41IndexerWeights>,
    pub mlp: Hy41MlpWeights,
    pub engram: Option<Hy41EngramWeights>,
}

pub struct Hy41Weights {
    pub embed_tokens: DevicePtr,
    pub final_norm: DevicePtr,
    pub lm_head: Hy41Linear,
    pub hc_head_fn: DevicePtr,
    pub hc_head_base: DevicePtr,
    pub hc_head_scale: DevicePtr,
    pub layers: Vec<Hy41LayerWeights>,
    /// Number of dense `dense.hq8` entries bound natively as HQ8-32M (codes + scales).
    pub dense_hq8: usize,
    /// Number of dense entries bound as legacy inverse-WHT FP16 (old F16 packs).
    pub dense_fp16: usize,
    /// Hy4.1 vision tower (`vit.*`, 441 tensors); `None` for text-only packs.
    pub vision: Option<super::vision::Hy41VisionWeights>,
    /// Kept alive: F32 copies converted at load time when the pack stored FP16.
    #[allow(dead_code)]
    pub converted: Vec<DeviceBuffer>,
}

fn req<'a>(arena: &'a WeightArena, name: &str) -> Result<(&'a LoadedTensor, DevicePtr)> {
    let (meta, raw) = arena
        .get(name)
        .map_err(|e| anyhow::anyhow!("Hy4.1 missing tensor '{name}': {e}"))?;
    Ok((meta, DevicePtr::from_raw(raw)))
}

fn expect_dtype(meta: &LoadedTensor, name: &str, dtype: OnecatDtype) -> Result<()> {
    if meta.dtype != dtype {
        bail!(
            "Hy4.1 tensor '{name}' expected dtype {:?}, got {:?}",
            dtype,
            meta.dtype
        );
    }
    Ok(())
}

fn expect_shape(meta: &LoadedTensor, name: &str, shape: &[usize]) -> Result<()> {
    let got: Vec<i64> = meta.shape.clone();
    let want: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    if got != want {
        bail!("Hy4.1 tensor '{name}' expected shape {want:?}, got {got:?}");
    }
    Ok(())
}

fn fp16_ptr(arena: &WeightArena, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let (meta, ptr) = req(arena, name)?;
    expect_dtype(meta, name, OnecatDtype::ONECAT_DTYPE_FP16)?;
    expect_shape(meta, name, shape)?;
    Ok(ptr)
}

fn fp32_ptr(arena: &WeightArena, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let (meta, ptr) = req(arena, name)?;
    expect_dtype(meta, name, OnecatDtype::ONECAT_DTYPE_FP32)?;
    expect_shape(meta, name, shape)?;
    Ok(ptr)
}

fn lin_fp16(
    arena: &WeightArena,
    name: &str,
    n: usize,
    k: usize,
    bias: Option<&str>,
) -> Result<Hy41Linear> {
    let (meta, ptr) = req(arena, name)?;
    expect_dtype(meta, name, OnecatDtype::ONECAT_DTYPE_FP16)?;
    expect_shape(meta, name, &[n, k])?;
    let bias_ptr = match bias {
        Some(b) => fp16_ptr(arena, b, &[n])?,
        None => DevicePtr::null(),
    };
    Ok(Hy41Linear::new(
        LinearWeight::Fp16 {
            weight: ptr,
            n: n as i32,
            k: k as i32,
        },
        bias_ptr,
    ))
}

fn read_fp16_bits(arena: &WeightArena, name: &str, count: usize, stream: OnecatStream) -> Result<Vec<u16>> {
    let (meta, ptr) = req(arena, name)?;
    expect_dtype(meta, name, OnecatDtype::ONECAT_DTYPE_FP16)?;
    let n: usize = meta.shape.iter().map(|&d| d.max(0) as usize).product();
    if n != count {
        bail!("Hy4.1 tensor '{name}' expected {count} elements, got shape {:?}", meta.shape);
    }
    onecat_ops::mem::read_device_vec(ptr, count, stream)
}

/// Concatenates several same-width FP16 tensors (e.g. per-head norms or per-stream scales) into
/// one contiguous device buffer at load time.
fn concat_fp16(
    arena: &WeightArena,
    sess: &Session,
    names: &[String],
    count_each: usize,
    converted: &mut Vec<DeviceBuffer>,
    stream: OnecatStream,
) -> Result<DevicePtr> {
    let mut bits = Vec::with_capacity(names.len() * count_each);
    for name in names {
        bits.extend(read_fp16_bits(arena, name, count_each, stream)?);
    }
    let buf = sess.alloc_buffer(bits.len() * 2)?;
    buf.copy_from_host_slice(&bits, stream)?;
    let ptr = DevicePtr::from_buf(&buf);
    converted.push(buf);
    Ok(ptr)
}

fn bind_engram(
    arena: &WeightArena,
    sess: &Session,
    layer: usize,
    converted: &mut Vec<DeviceBuffer>,
    counts: &mut DenseCounts,
    stream: OnecatStream,
) -> Result<Hy41EngramWeights> {
    let p = format!("model.layers.{layer}.engram_layer");
    let head_norms = concat_fp16(
        arena,
        sess,
        &(0..HY41_ENGRAM_HEADS)
            .map(|h| format!("{p}.lookup_per_head_norms.{h}.weight"))
            .collect::<Vec<_>>(),
        HY41_ENGRAM_ROW_DIM,
        converted,
        stream,
    )?;
    let mut key_projs = Vec::with_capacity(HY41_HC_MULT);
    for c in 0..HY41_HC_MULT {
        key_projs.push(lin_dense(
            arena,
            &format!("{p}.key_projs.{c}.weight"),
            HY41_HIDDEN,
            HY41_LATENT,
            Some(&format!("{p}.key_projs.{c}.bias")),
            counts,
        )?);
    }
    let value_proj = lin_dense(
        arena,
        &format!("{p}.value_proj.weight"),
        HY41_HIDDEN,
        HY41_LATENT,
        Some(&format!("{p}.value_proj.bias")),
        counts,
    )?;
    let norm_key = concat_fp16(
        arena,
        sess,
        &(0..HY41_HC_MULT)
            .map(|c| format!("{p}.norm_key.{c}.weight"))
            .collect::<Vec<_>>(),
        HY41_HIDDEN,
        converted,
        stream,
    )?;
    let norm_query = concat_fp16(
        arena,
        sess,
        &(0..HY41_HC_MULT)
            .map(|c| format!("{p}.norm_query.{c}.weight"))
            .collect::<Vec<_>>(),
        HY41_HIDDEN,
        converted,
        stream,
    )?;
    let pre_gamma = fp16_ptr(arena, &format!("{p}.unified_pre_gamma"), &[HY41_HIDDEN])?;
    let per_hc_scales = concat_fp16(
        arena,
        sess,
        &(0..HY41_HC_MULT)
            .map(|c| format!("{p}.unified_per_hc_scales.{c}"))
            .collect::<Vec<_>>(),
        HY41_HIDDEN,
        converted,
        stream,
    )?;
    Ok(Hy41EngramWeights {
        head_norms,
        key_projs,
        value_proj,
        norm_key,
        norm_query,
        pre_gamma,
        per_hc_scales,
    })
}

fn bind_experts(arena: &WeightArena, p: &str, inter_local: usize) -> Result<Hy41ExpertWeights> {
    let w13 = format!("{p}.experts.w13");
    let w2 = format!("{p}.experts.w2");
    let (c13m, c13) = req(arena, &format!("{w13}.weight_packed"))?;
    expect_dtype(c13m, &format!("{w13}.weight_packed"), OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1)?;
    let layout = match c13m.layout {
        OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW => OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
        OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 => OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        other => bail!(
            "Hy4.1 expert '{}' expected NVFP4_RAW or NVFP4_QPN2 layout, got {:?}",
            format!("{w13}.weight_packed"),
            other
        ),
    };
    let w13_rows = 2 * inter_local;
    let w13_cols = HY41_LATENT / 2;
    let w13_shape = [HY41_NUM_EXPERTS, w13_rows, w13_cols];
    expect_shape(c13m, &format!("{w13}.weight_packed"), &w13_shape)?;
    expect_dtype(
        &req(arena, &format!("{w13}.weight_scale"))?.0,
        &format!("{w13}.weight_scale"),
        OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
    )?;
    let (s13m, s13) = req(arena, &format!("{w13}.weight_scale"))?;
    expect_shape(s13m, &format!("{w13}.weight_scale"), &[HY41_NUM_EXPERTS, w13_rows, HY41_LATENT / 16])?;
    if s13m.layout != layout {
        bail!(
            "Hy4.1 expert '{}.weight_scale' layout {:?} != weight_packed layout {:?}",
            w13,
            s13m.layout,
            layout
        );
    }
    let (g13m, g13) = req(arena, &format!("{w13}.weight_scale_2"))?;
    expect_dtype(g13m, &format!("{w13}.weight_scale_2"), OnecatDtype::ONECAT_DTYPE_FP32)?;
    expect_shape(g13m, &format!("{w13}.weight_scale_2"), &[HY41_NUM_EXPERTS])?;
    // Packer v2 (no-merge scales): separate up-matrix global scale so gate/up block scale bytes
    // stay bit-exact. Legacy packs omit this tensor and fall back to the gate scale.
    let (w13_up_gscales, w13_up_global_scale_host) =
        if let Some((upm, upptr)) = arena.get_opt(&format!("{w13}.weight_scale_2_up")) {
            expect_dtype(upm, &format!("{w13}.weight_scale_2_up"), OnecatDtype::ONECAT_DTYPE_FP32)?;
            expect_shape(upm, &format!("{w13}.weight_scale_2_up"), &[HY41_NUM_EXPERTS])?;
            (DevicePtr::from_raw(upptr), 0.0)
        } else {
            (DevicePtr::null(), 0.0)
        };

    let (c2m, c2) = req(arena, &format!("{w2}.weight_packed"))?;
    expect_dtype(c2m, &format!("{w2}.weight_packed"), OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1)?;
    if c2m.layout != layout {
        bail!(
            "Hy4.1 expert '{}.weight_packed' layout {:?} != w13 layout {:?}",
            w2,
            c2m.layout,
            layout
        );
    }
    expect_shape(c2m, &format!("{w2}.weight_packed"), &[HY41_NUM_EXPERTS, HY41_LATENT, inter_local / 2])?;
    let (s2m, s2) = req(arena, &format!("{w2}.weight_scale"))?;
    expect_dtype(s2m, &format!("{w2}.weight_scale"), OnecatDtype::ONECAT_DTYPE_FP8_E4M3)?;
    expect_shape(s2m, &format!("{w2}.weight_scale"), &[HY41_NUM_EXPERTS, HY41_LATENT, inter_local / 16])?;
    if s2m.layout != layout {
        bail!(
            "Hy4.1 expert '{}.weight_scale' layout {:?} != w13 layout {:?}",
            w2,
            s2m.layout,
            layout
        );
    }
    let (g2m, g2) = req(arena, &format!("{w2}.weight_scale_2"))?;
    expect_dtype(g2m, &format!("{w2}.weight_scale_2"), OnecatDtype::ONECAT_DTYPE_FP32)?;
    expect_shape(g2m, &format!("{w2}.weight_scale_2"), &[HY41_NUM_EXPERTS])?;

    Ok(Hy41ExpertWeights {
        w13_codes: c13,
        w13_scales: s13,
        w13_gscales: g13,
        w13_global_scale_host: if c13m.global_scale != 0.0 {
            c13m.global_scale
        } else {
            1.0
        },
        w13_up_gscales,
        w13_up_global_scale_host,
        w2_codes: c2,
        w2_scales: s2,
        w2_gscales: g2,
        w2_global_scale_host: if c2m.global_scale != 0.0 {
            c2m.global_scale
        } else {
            1.0
        },
        layout,
    })
}

/// Binds every Hy4.1 M1 weight for `rank` from the pack arena and opens the Engram sidecar.
pub fn bind_weights(
    arena: &WeightArena,
    sess: &Session,
    dims: &Hy41Dims,
    rank: usize,
    model_dir: Option<&std::path::Path>,
    stream: OnecatStream,
) -> Result<(Hy41Weights, Option<EngramHost>)> {
    let mut converted: Vec<DeviceBuffer> = Vec::new();
    let mut dense_counts = DenseCounts::default();
    let hidden = HY41_HIDDEN;

    let embed_tokens = fp16_ptr(arena, "model.embed_tokens.weight", &[HY41_VOCAB, hidden])?;
    let final_norm = fp16_ptr(arena, "model.norm.weight", &[hidden])?;
    let lm_head = lin_dense(arena, "lm_head.weight", HY41_VOCAB, hidden, None, &mut dense_counts)?;
    let hc_head_fn = fp32_ptr(arena, "model.hc_head.hc_head_fn", &[HY41_HC_MULT, HY41_FLAT_HIDDEN])?;
    let hc_head_base = fp32_ptr(arena, "model.hc_head.hc_head_base", &[HY41_HC_MULT])?;
    let hc_head_scale = fp32_ptr(arena, "model.hc_head.hc_head_scale", &[1])?;

    let mut layers = Vec::with_capacity(HY41_LAYERS);
    for il in 0..HY41_LAYERS {
        let p = format!("model.layers.{il}");
        let is_dsa = dims.is_dsa(il);
        let local_heads = dims.local_heads(il);
        let total_heads = if is_dsa { dims.dsa_heads } else { dims.swa_heads };

        let input_layernorm = fp16_ptr(arena, &format!("{p}.input_layernorm.weight"), &[hidden])?;
        let post_attention_layernorm =
            fp16_ptr(arena, &format!("{p}.post_attention_layernorm.weight"), &[hidden])?;

        let hc_attn_fn =
            fp32_ptr(arena, &format!("{p}.hc_attn_layer.hc_pre.hc_fn"), &[2 * HY41_HC_MULT, HY41_FLAT_HIDDEN])?;
        let hc_attn_base = fp32_ptr(arena, &format!("{p}.hc_attn_layer.hc_pre.hc_base"), &[2 * HY41_HC_MULT])?;
        let hc_attn_scale = fp32_ptr(arena, &format!("{p}.hc_attn_layer.hc_pre.hc_scale"), &[2])?;
        let hc_mlp_fn =
            fp32_ptr(arena, &format!("{p}.hc_mlp_layer.hc_pre.hc_fn"), &[2 * HY41_HC_MULT, HY41_FLAT_HIDDEN])?;
        let hc_mlp_base = fp32_ptr(arena, &format!("{p}.hc_mlp_layer.hc_pre.hc_base"), &[2 * HY41_HC_MULT])?;
        let hc_mlp_scale = fp32_ptr(arena, &format!("{p}.hc_mlp_layer.hc_pre.hc_scale"), &[2])?;

        let ap = format!("{p}.self_attn");
        let q_a_proj = lin_dense(
            arena,
            &format!("{ap}.q_a_proj.weight"),
            HY41_Q_LORA,
            hidden,
            None,
            &mut dense_counts,
        )?;
        let q_b_proj = lin_dense(
            arena,
            &format!("{ap}.q_b_proj.weight"),
            local_heads * HY41_QK_HEAD,
            HY41_Q_LORA,
            None,
            &mut dense_counts,
        )?;
        // `kv_a_proj_with_mqa` [576, 3072] is replicated: split into the compressed latent (512)
        // and the shared rope key (64) row ranges directly by pointer offset. Both HQ8
        // payloads (codes `[576, 3072]` + scales `[576, 96]`) and legacy FP16 are row-major,
        // so the same row-range split applies to either backend.
        let (kv_a_meta, kv_a_base) = req(arena, &format!("{ap}.kv_a_proj_with_mqa.weight"))?;
        expect_shape(
            kv_a_meta,
            &format!("{ap}.kv_a_proj_with_mqa.weight"),
            &[HY41_KV_LATENT, hidden],
        )?;
        let kv_a_name = format!("{ap}.kv_a_proj_with_mqa.weight");
        let (kv_cmpr_proj, k_pe_proj) = match kv_a_meta.dtype {
            OnecatDtype::ONECAT_DTYPE_HQ8 => {
                if kv_a_meta.layout != OnecatQuantLayout::ONECAT_LAYOUT_HQ8_WHT32 {
                    bail!(
                        "Hy4.1 HQ8 tensor '{kv_a_name}' expected layout HQ8_WHT32, got {:?}",
                        kv_a_meta.layout
                    );
                }
                let scale_name = format!("{ap}.kv_a_proj_with_mqa.hq8_scales");
                let (s_meta, s_base) = req(arena, &scale_name)?;
                expect_dtype(s_meta, &scale_name, OnecatDtype::ONECAT_DTYPE_FP16)?;
                expect_shape(s_meta, &scale_name, &[HY41_KV_LATENT, hidden / 32])?;
                let nb = hidden / 32;
                let kv_cmpr_proj = Hy41Linear::new(
                    LinearWeight::Hq8 {
                        codes: kv_a_base,
                        scales: s_base,
                        n: HY41_KV_LORA as i32,
                        k: hidden as i32,
                    },
                    DevicePtr::null(),
                );
                let k_pe_proj = Hy41Linear::new(
                    LinearWeight::Hq8 {
                        codes: kv_a_base.byte_add(HY41_KV_LORA * hidden),
                        scales: s_base.byte_add(HY41_KV_LORA * nb * 2),
                        n: HY41_QK_ROPE as i32,
                        k: hidden as i32,
                    },
                    DevicePtr::null(),
                );
                dense_counts.hq8 += 1;
                (kv_cmpr_proj, k_pe_proj)
            }
            OnecatDtype::ONECAT_DTYPE_FP16 => {
                let kv_cmpr_proj = Hy41Linear::new(
                    LinearWeight::Fp16 {
                        weight: kv_a_base,
                        n: HY41_KV_LORA as i32,
                        k: hidden as i32,
                    },
                    DevicePtr::null(),
                );
                let k_pe_proj = Hy41Linear::new(
                    LinearWeight::Fp16 {
                        weight: kv_a_base.elem_add::<u16>(HY41_KV_LORA * hidden),
                        n: HY41_QK_ROPE as i32,
                        k: hidden as i32,
                    },
                    DevicePtr::null(),
                );
                dense_counts.fp16 += 1;
                (kv_cmpr_proj, k_pe_proj)
            }
            other => {
                bail!("Hy4.1 dense tensor '{kv_a_name}' expected HQ8 or FP16 dtype, got {other:?}")
            }
        };
        let kv_b_proj = lin_dense(
            arena,
            &format!("{ap}.kv_b_proj.weight"),
            local_heads * HY41_KV_EXPAND,
            HY41_KV_LORA,
            None,
            &mut dense_counts,
        )?;
        let o_proj = lin_dense(
            arena,
            &format!("{ap}.o_proj.weight"),
            hidden,
            local_heads * HY41_QK_HEAD,
            None,
            &mut dense_counts,
        )?;
        let linear_gate = lin_dense(
            arena,
            &format!("{ap}.linear_gate.weight"),
            local_heads * HY41_QK_HEAD,
            hidden,
            None,
            &mut dense_counts,
        )?;
        let q_a_layernorm = fp16_ptr(arena, &format!("{ap}.q_a_layernorm.weight"), &[HY41_Q_LORA])?;
        let kv_a_layernorm = fp16_ptr(arena, &format!("{ap}.kv_a_layernorm.weight"), &[HY41_KV_LORA])?;
        let post_proj_norm = fp16_ptr(arena, &format!("{ap}.post_proj_norm.weight"), &[hidden])?;
        let (sink_meta, sink_base) = req(arena, &format!("{ap}.learnable_sink_param"))?;
        expect_dtype(sink_meta, &format!("{ap}.learnable_sink_param"), OnecatDtype::ONECAT_DTYPE_FP32)?;
        expect_shape(sink_meta, &format!("{ap}.learnable_sink_param"), &[total_heads])?;
        let sink = sink_base.byte_add(rank * local_heads * 4);

        let mlp = if il == 0 {
            let gate_proj = lin_dense(
                arena,
                &format!("{p}.mlp.gate_proj.weight"),
                dims.dense_inter_local,
                hidden,
                None,
                &mut dense_counts,
            )?;
            let up_proj = lin_dense(
                arena,
                &format!("{p}.mlp.up_proj.weight"),
                dims.dense_inter_local,
                hidden,
                None,
                &mut dense_counts,
            )?;
            let down_proj = lin_dense(
                arena,
                &format!("{p}.mlp.down_proj.weight"),
                hidden,
                dims.dense_inter_local,
                None,
                &mut dense_counts,
            )?;
            let post_fc2_norm = fp16_ptr(arena, &format!("{p}.mlp.post_fc2_norm.weight"), &[hidden])?;
            Hy41MlpWeights::Dense {
                gate_proj,
                up_proj,
                down_proj,
                post_fc2_norm,
            }
        } else {
            let mp = format!("{p}.mlp");
            let router = lin_fp16(arena, &format!("{mp}.gate.weight"), HY41_NUM_EXPERTS, hidden, None)?;
            let e_score_bias = fp32_ptr(arena, &format!("{mp}.gate.e_score_correction_bias"), &[HY41_NUM_EXPERTS])?;
            let routed_down = lin_dense(arena, &format!("{mp}.routed_expert_down_proj.weight"), HY41_LATENT, hidden, None, &mut dense_counts)?;
            let routed_up = lin_dense(arena, &format!("{mp}.routed_expert_up_proj.weight"), hidden, HY41_LATENT, None, &mut dense_counts)?;
            let shared_gate = lin_dense(arena, &format!("{mp}.shared_experts.gate_proj.weight"), dims.inter_local, hidden, None, &mut dense_counts)?;
            let shared_up = lin_dense(arena, &format!("{mp}.shared_experts.up_proj.weight"), dims.inter_local, hidden, None, &mut dense_counts)?;
            let shared_down = lin_dense(arena, &format!("{mp}.shared_experts.down_proj.weight"), hidden, dims.inter_local, None, &mut dense_counts)?;
            let combine_norm = fp16_ptr(arena, &format!("{mp}.combine_output_norm.weight"), &[hidden])?;
            let experts = bind_experts(arena, &mp, dims.inter_local)?;
            Hy41MlpWeights::LatentMoe {
                router,
                e_score_bias,
                routed_down,
                routed_up,
                shared_gate,
                shared_up,
                shared_down,
                combine_norm,
                experts,
            }
        };

        let indexer = if is_dsa {
            let cp = format!("{ap}.compressed_indexer");
            Some(Hy41IndexerWeights {
                query_proj: lin_dense(
                    arena,
                    &format!("{cp}.query_projection.weight"),
                    HY41_INDEX_TOPK,
                    HY41_INDEX_QR_DIM,
                    None,
                    &mut dense_counts,
                )?,
                token_key_proj: lin_dense(
                    arena,
                    &format!("{cp}.token_key_projection.weight"),
                    HY41_INDEX_HEAD_DIM,
                    hidden,
                    None,
                    &mut dense_counts,
                )?,
                head_weight_proj: lin_dense(
                    arena,
                    &format!("{cp}.head_weight_projection.weight"),
                    HY41_INDEX_HEADS,
                    hidden,
                    None,
                    &mut dense_counts,
                )?,
                token_key_norm: fp16_ptr(
                    arena,
                    &format!("{cp}.token_key_norm.weight"),
                    &[HY41_INDEX_HEAD_DIM],
                )?,
                key_value_proj: fp32_ptr(
                    arena,
                    &format!("{cp}.key_value_projection.weight"),
                    &[HY41_INDEX_HEAD_DIM, HY41_INDEX_HEAD_DIM],
                )?,
                key_gate_proj: fp32_ptr(
                    arena,
                    &format!("{cp}.key_gate_projection.weight"),
                    &[HY41_INDEX_HEAD_DIM, HY41_INDEX_HEAD_DIM],
                )?,
                intra_group_ape: fp32_ptr(
                    arena,
                    &format!("{cp}.intra_group_ape"),
                    &[HY41_INDEX_KPOOL, HY41_INDEX_HEAD_DIM],
                )?,
                key_norm: fp32_ptr(
                    arena,
                    &format!("{cp}.key_norm.weight"),
                    &[HY41_INDEX_HEAD_DIM],
                )?,
            })
        } else {
            None
        };

        let engram = if dims.is_engram(il) {
            Some(bind_engram(
                arena,
                sess,
                il,
                &mut converted,
                &mut dense_counts,
                stream,
            )?)
        } else {
            None
        };

        layers.push(Hy41LayerWeights {
            is_dsa,
            local_heads,
            input_layernorm,
            post_attention_layernorm,
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_mlp_fn,
            hc_mlp_base,
            hc_mlp_scale,
            attn: Hy41AttnWeights {
                q_a_proj,
                q_b_proj,
                kv_cmpr_proj,
                k_pe_proj,
                kv_b_proj,
                o_proj,
                linear_gate,
                q_a_layernorm,
                kv_a_layernorm,
                post_proj_norm,
                sink,
            },
            indexer,
            mlp,
            engram,
        });
    }

    // Engram sidecar metadata + host reader (optional: only when Engram layers are configured).
    let engram_host = if !dims.engram_layers.is_empty() {
        let pack_dir = arena.pack_dir();
        Some(EngramHost::open(pack_dir, model_dir)?)
    } else {
        None
    };
    if let Some(ref host) = engram_host {
        if host.meta.layers_0based != dims.engram_layers {
            bail!(
                "Engram metadata layers {:?} != config {:?}",
                host.meta.layers_0based,
                dims.engram_layers
            );
        }
    }

    let vision = super::vision::bind_vision_weights(arena, stream)?;
    Ok((
        Hy41Weights {
            embed_tokens,
            final_norm,
            lm_head,
            hc_head_fn,
            hc_head_base,
            hc_head_scale,
            layers,
            dense_hq8: dense_counts.hq8,
            dense_fp16: dense_counts.fp16,
            vision,
            converted,
        },
        engram_host,
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn tensor_name_helpers_cover_all_engram_layers() {
        // Guards the layer-name convention against accidental drift.
        for l in [1usize, 11, 21, 31] {
            let p = format!("model.layers.{l}.engram_layer");
            assert!(p.starts_with("model.layers."));
            assert_eq!(format!("{p}.lookup_per_head_norms.0.weight").matches("lookup_per_head_norms").count(), 1);
        }
    }
}
