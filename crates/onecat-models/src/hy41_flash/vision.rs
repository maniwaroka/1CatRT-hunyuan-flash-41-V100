// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat-loc-exempt: cohesive Hy4.1-flash DFly2.1 drafter state machine, target verify and MTP sync
// 1Cat-vLLM 2.3.0 — Hy4.1-flash 27-layer ViT + `rmsnorm_mlp_adapter` encoder.
//
// Architecture (vLLM `models/hy_v4/common/vision.py`, Strata `hy4_vision.hip.h`, verified
// against `hybrid/rest.safetensors` `vit.*` weights):
//   - patch embed: Conv2d(3 -> 1152, k=16, s=16) on row-major patches normalized
//     `(x/255 - 0.5)/0.5`, with per-image bilinearly interpolated learned 128x128 pos grid
//     (`scale_factor = ((h+0.1)/128, (w+0.1)/128)`, `align_corners=False`, row 0 unused CLS).
//   - 27 pre-LayerNorm blocks (hidden 1152, 16 heads x 72, ffn 4304, biased q/k/v/o, full
//     bidirectional attention within the image, tanh-approx GELU FFN, fp16 residual).
//   - adapter: RMSNorm -> 2x2 merge in Conv2d `(c, dy, dx)` order -> proj.0 [4608,4608] ->
//     erf GELU -> proj.2 [3072,4608] -> row-major rows of `cols+1` cells with the learned
//     `image_newline` at the trailing column of every row.
//
// Output rows are FP16 `[rows*(cols+1), 3072]` scattered into the token embeddings at the
// positions produced by the engine's vision chunk routing.

use anyhow::{Result, bail};
use onecat_ops::linear::gemm_fp16;
use onecat_ops::norm_hc::rms_norm_fp16;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatRmsNormDesc,
    OnecatStream, OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionSdpaDesc,
    Session,
};
use onecat_weights::WeightArena;

use crate::VisionStepInput;
use crate::hy41_flash::types::{Hy41Linear, f16_to_f32};
use crate::LinearWeight;

pub const HY41_VIT_HIDDEN: usize = 1152;
pub const HY41_VIT_HEADS: usize = 16;
pub const HY41_VIT_HEAD_DIM: usize = 72;
pub const HY41_VIT_LAYERS: usize = 27;
pub const HY41_VIT_FFN: usize = 4304;
pub const HY41_VIT_PATCH: usize = 16;
pub const HY41_VIT_MERGE: usize = 2;
pub const HY41_VIT_PATCH_DIM: usize = 3 * HY41_VIT_PATCH * HY41_VIT_PATCH; // 768
pub const HY41_VIT_MERGE_DIM: usize = HY41_VIT_HIDDEN * HY41_VIT_MERGE * HY41_VIT_MERGE; // 4608
pub const HY41_VIT_OUT_HIDDEN: usize = 3072;
pub const HY41_VIT_POS_EDGE: usize = 128;
pub const HY41_VIT_POS_ROWS: usize = HY41_VIT_POS_EDGE * HY41_VIT_POS_EDGE + 1; // 16385
pub const HY41_VIT_EPS: f32 = 1e-5;
/// Official `max_pixels = 2048*2048` -> at most 16384 patches / 4096 merged cells.
pub const HY41_VIT_MAX_PATCHES: usize = 2048 * 2048 / (HY41_VIT_PATCH * HY41_VIT_PATCH);

#[derive(Clone, Copy)]
pub struct Hy41VisionLayerWeights {
    pub input_ln_w: DevicePtr,
    pub input_ln_b: DevicePtr,
    pub post_ln_w: DevicePtr,
    pub post_ln_b: DevicePtr,
    pub q: Hy41Linear,
    pub k: Hy41Linear,
    pub v: Hy41Linear,
    pub o: Hy41Linear,
    pub fc1: Hy41Linear,
    pub fc2: Hy41Linear,
}

pub struct Hy41VisionWeights {
    pub patch_w: DevicePtr,
    pub patch_b: DevicePtr,
    /// FP32 copy of `vit.embeddings.position_embedding.weight` (row 0 = unused CLS row).
    pub pos_table_f32: Vec<f32>,
    pub layers: Vec<Hy41VisionLayerWeights>,
    pub perceive_norm_w: DevicePtr,
    pub proj0: Hy41Linear,
    pub proj2: Hy41Linear,
    pub image_newline: DevicePtr,
}

fn req(arena: &WeightArena, name: &str) -> Result<(DevicePtr, Vec<usize>)> {
    let (meta, raw) = arena
        .get(name)
        .map_err(|e| anyhow::anyhow!("Hy4.1 vision missing tensor '{name}': {e}"))?;
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!(
            "Hy4.1 vision tensor '{name}' expected FP16, got {:?} (was the pack built with vision?)",
            meta.dtype
        );
    }
    let shape: Vec<usize> = meta.shape.iter().map(|&d| d.max(0) as usize).collect();
    Ok((DevicePtr::from_raw(raw), shape))
}

fn fp16_ptr(arena: &WeightArena, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let (ptr, got) = req(arena, name)?;
    if got != shape {
        bail!("Hy4.1 vision tensor '{name}' expected shape {shape:?}, got {got:?}");
    }
    Ok(ptr)
}

fn fp16_linear(
    arena: &WeightArena,
    name: &str,
    bias: &str,
    n: usize,
    k: usize,
) -> Result<Hy41Linear> {
    let (w, wshape) = req(arena, name)?;
    // Conv2d weights (`[out, in, kh, kw]`, e.g. proj.0 `[4608,1152,2,2]` / proj.2
    // `[3072,4608,1,1]`) flatten row-major to `[out, in*kh*kw]` exactly like `[n, k]`.
    let total_in: usize = wshape.iter().skip(1).product();
    if wshape.first() != Some(&n) || total_in != k {
        bail!("Hy4.1 vision linear '{name}' expected [{n}, {k}] (or Conv2d [{n}, ...] with {k} inputs), got {wshape:?}");
    }
    let b = fp16_ptr(arena, bias, &[n])?;
    Ok(Hy41Linear::new(
        LinearWeight::Fp16 {
            weight: w,
            n: n as i32,
            k: k as i32,
        },
        b,
    ))
}

/// Binds the 441 replicated `vit.*` tensors from the `.1cw` arena. Returns `Ok(None)` for a
/// text-only pack (no `vit.*` tensors), so text-only inference keeps zero vision VRAM.
pub fn bind_vision_weights(
    arena: &WeightArena,
    stream: OnecatStream,
) -> Result<Option<Hy41VisionWeights>> {
    if !arena.has("vit.embeddings.patch_embedding.weight") {
        return Ok(None);
    }
    let patch_w = fp16_ptr(
        arena,
        "vit.embeddings.patch_embedding.weight",
        &[HY41_VIT_HIDDEN, 3, HY41_VIT_PATCH, HY41_VIT_PATCH],
    )?;
    let patch_b = fp16_ptr(
        arena,
        "vit.embeddings.patch_embedding.bias",
        &[HY41_VIT_HIDDEN],
    )?;
    let (pos_ptr, pos_shape) = req(arena, "vit.embeddings.position_embedding.weight")?;
    if pos_shape != [HY41_VIT_POS_ROWS, HY41_VIT_HIDDEN] {
        bail!(
            "Hy4.1 vision position_embedding expected [{}, {}], got {pos_shape:?}",
            HY41_VIT_POS_ROWS,
            HY41_VIT_HIDDEN
        );
    }
    let pos_bits: Vec<u16> = onecat_ops::mem::read_device_vec(
        pos_ptr,
        HY41_VIT_POS_ROWS * HY41_VIT_HIDDEN,
        stream,
    )?;
    let pos_table_f32: Vec<f32> = pos_bits.into_iter().map(f16_to_f32).collect();

    let mut layers = Vec::with_capacity(HY41_VIT_LAYERS);
    for il in 0..HY41_VIT_LAYERS {
        let p = format!("vit.layers.{il}");
        layers.push(Hy41VisionLayerWeights {
            input_ln_w: fp16_ptr(arena, &format!("{p}.input_layernorm.weight"), &[HY41_VIT_HIDDEN])?,
            input_ln_b: fp16_ptr(arena, &format!("{p}.input_layernorm.bias"), &[HY41_VIT_HIDDEN])?,
            post_ln_w: fp16_ptr(
                arena,
                &format!("{p}.post_attention_layernorm.weight"),
                &[HY41_VIT_HIDDEN],
            )?,
            post_ln_b: fp16_ptr(
                arena,
                &format!("{p}.post_attention_layernorm.bias"),
                &[HY41_VIT_HIDDEN],
            )?,
            q: fp16_linear(
                arena,
                &format!("{p}.self_attn.q_proj.weight"),
                &format!("{p}.self_attn.q_proj.bias"),
                HY41_VIT_HIDDEN,
                HY41_VIT_HIDDEN,
            )?,
            k: fp16_linear(
                arena,
                &format!("{p}.self_attn.k_proj.weight"),
                &format!("{p}.self_attn.k_proj.bias"),
                HY41_VIT_HIDDEN,
                HY41_VIT_HIDDEN,
            )?,
            v: fp16_linear(
                arena,
                &format!("{p}.self_attn.v_proj.weight"),
                &format!("{p}.self_attn.v_proj.bias"),
                HY41_VIT_HIDDEN,
                HY41_VIT_HIDDEN,
            )?,
            o: fp16_linear(
                arena,
                &format!("{p}.self_attn.o_proj.weight"),
                &format!("{p}.self_attn.o_proj.bias"),
                HY41_VIT_HIDDEN,
                HY41_VIT_HIDDEN,
            )?,
            fc1: fp16_linear(
                arena,
                &format!("{p}.mlp.dense_h_to_4h.weight"),
                &format!("{p}.mlp.dense_h_to_4h.bias"),
                HY41_VIT_FFN,
                HY41_VIT_HIDDEN,
            )?,
            fc2: fp16_linear(
                arena,
                &format!("{p}.mlp.dense_4h_to_h.weight"),
                &format!("{p}.mlp.dense_4h_to_h.bias"),
                HY41_VIT_HIDDEN,
                HY41_VIT_FFN,
            )?,
        });
    }
    let perceive_norm_w = fp16_ptr(arena, "vit.perceive.norm.weight", &[HY41_VIT_HIDDEN])?;
    let proj0 = fp16_linear(
        arena,
        "vit.perceive.proj.0.weight",
        "vit.perceive.proj.0.bias",
        HY41_VIT_MERGE_DIM,
        HY41_VIT_MERGE_DIM,
    )?;
    let proj2 = fp16_linear(
        arena,
        "vit.perceive.proj.2.weight",
        "vit.perceive.proj.2.bias",
        HY41_VIT_OUT_HIDDEN,
        HY41_VIT_MERGE_DIM,
    )?;
    let image_newline = fp16_ptr(arena, "vit.perceive.image_newline", &[HY41_VIT_OUT_HIDDEN])?;
    Ok(Some(Hy41VisionWeights {
        patch_w,
        patch_b,
        pos_table_f32,
        layers,
        perceive_norm_w,
        proj0,
        proj2,
        image_newline,
    }))
}

/// Bilinear interpolation of the learned 128x128 position grid to a `gh x gw` patch grid,
/// matching torch `F.interpolate(scale_factor=((gh+0.1)/128, (gw+0.1)/128),
/// mode="bilinear", align_corners=False)` and Strata's `k_posemb` (FP32 math, FP16 output).
pub fn hy41_pos_embed_fp16(table_f32: &[f32], gh: usize, gw: usize) -> Result<Vec<u16>> {
    // The learned table is 128x128, but torch F.interpolate accepts any output grid that
    // fits the configured pixel budget; tall/wide images can have a side >128 patches
    // (e.g. a 1320x2848 portrait -> 82x178). Only the total patch budget is bounded.
    let patches = gh
        .checked_mul(gw)
        .ok_or_else(|| anyhow::anyhow!("hy41_pos_embed_fp16: grid {gh}x{gw} overflow"))?;
    if gh == 0 || gw == 0 || patches > HY41_VIT_MAX_PATCHES {
        bail!(
            "hy41_pos_embed_fp16: invalid grid {gh}x{gw} (max {HY41_VIT_MAX_PATCHES} patches)"
        );
    }
    let edge = HY41_VIT_POS_EDGE;
    let d = HY41_VIT_HIDDEN;
    if table_f32.len() < HY41_VIT_POS_ROWS * d {
        bail!("hy41_pos_embed_fp16: position table too small");
    }
    // Torch's upsample_bilinear2d copies an axis unchanged when output_size == input_size
    // (the full 128x128 grid), otherwise the scale is 1 / ((size + 0.1) / 128).
    let sy = if gh == edge {
        1.0f32
    } else {
        (1.0f64 / ((gh as f64 + 0.1) / edge as f64)) as f32
    };
    let sx = if gw == edge {
        1.0f32
    } else {
        (1.0f64 / ((gw as f64 + 0.1) / edge as f64)) as f32
    };
    // Row 0 is the unused CLS row; the 128x128 grid starts at row 1.
    let grid = &table_f32[d..HY41_VIT_POS_ROWS * d];
    let mut out = vec![0u16; gh * gw * d];
    for y in 0..gh {
        let mut fy = sy * (y as f32 + 0.5) - 0.5;
        if fy < 0.0 {
            fy = 0.0;
        }
        let mut y0 = fy as usize;
        if y0 > edge - 1 {
            y0 = edge - 1;
        }
        let y1 = if y0 < edge - 1 { y0 + 1 } else { y0 };
        let ly = fy - y0 as f32;
        for x in 0..gw {
            let mut fx = sx * (x as f32 + 0.5) - 0.5;
            if fx < 0.0 {
                fx = 0.0;
            }
            let mut x0 = fx as usize;
            if x0 > edge - 1 {
                x0 = edge - 1;
            }
            let x1 = if x0 < edge - 1 { x0 + 1 } else { x0 };
            let lx = fx - x0 as f32;
            let row_a = &grid[(y0 * edge + x0) * d..(y0 * edge + x0 + 1) * d];
            let row_b = &grid[(y0 * edge + x1) * d..(y0 * edge + x1 + 1) * d];
            let row_c = &grid[(y1 * edge + x0) * d..(y1 * edge + x0 + 1) * d];
            let row_d = &grid[(y1 * edge + x1) * d..(y1 * edge + x1 + 1) * d];
            let dst = &mut out[(y * gw + x) * d..(y * gw + x + 1) * d];
            let (w_ly, w_x) = (1.0f32 - ly, 1.0f32 - lx);
            for k in 0..d {
                let top = w_x * row_a[k] + lx * row_b[k];
                let bot = w_x * row_c[k] + lx * row_d[k];
                dst[k] = onecat_weights::f32_to_f16(w_ly * top + ly * bot);
            }
        }
    }
    Ok(out)
}

fn gemm_lin(
    sess: &Session,
    lw: &Hy41Linear,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    beta: f32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    let LinearWeight::Fp16 { weight, n, k } = lw.weight else {
        bail!("Hy4.1 vision linear must be FP16");
    };
    let desc = OnecatGemmFp16Desc {
        a: a.as_ptr(),
        b: weight.as_ptr(),
        bias: lw.bias.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        beta,
        out_fp32,
        accumulate_fp32: true,
    };
    gemm_fp16(sess, &desc, stream)
}

/// Lazily grown vision encoder scratch (reused across images/steps).
struct VisionScratch {
    d_rgb: DeviceBuffer,
    d_hidden: DeviceBuffer,
    d_normed: DeviceBuffer,
    d_ff: DeviceBuffer,
    d_embeds: DeviceBuffer,
    d_positions: DeviceBuffer,
    d_cu: DeviceBuffer,
    max_patches: usize,
    max_embeds_rows: usize,
}

impl VisionScratch {
    fn empty(sess: &Session) -> Result<Self> {
        Ok(Self {
            d_rgb: sess.alloc_buffer(16)?,
            d_hidden: sess.alloc_buffer(16)?,
            d_normed: sess.alloc_buffer(16)?,
            d_ff: sess.alloc_buffer(16)?,
            d_embeds: sess.alloc_buffer(16)?,
            d_positions: sess.alloc_buffer(16)?,
            d_cu: sess.alloc_buffer(16)?,
            max_patches: 0,
            max_embeds_rows: 0,
        })
    }

    fn ensure(&mut self, sess: &Session, patches: usize, embeds_rows: usize) -> Result<()> {
        if patches > self.max_patches {
            // d_ff holds patches / q,k,v / fc1 (max N*4304*2) and the adapter intermediates
            // (M2*4608*2*2 + M2*3072*4 = N*4304*2 - N*... <= N*4304*2).
            let ff_bytes = patches * HY41_VIT_FFN * 2;
            let qkv_bytes = 3 * patches * HY41_VIT_HIDDEN * 2;
            let adapter_bytes =
                2 * (patches / 4) * HY41_VIT_MERGE_DIM * 2
                    + (patches / 4) * HY41_VIT_OUT_HIDDEN * 4;
            let ff_bytes = ff_bytes.max(qkv_bytes).max(adapter_bytes);
            self.d_rgb = sess.alloc_buffer(patches * HY41_VIT_PATCH_DIM)?;
            self.d_hidden = sess.alloc_buffer(patches * HY41_VIT_HIDDEN * 2)?;
            self.d_normed = sess.alloc_buffer(patches * HY41_VIT_HIDDEN * 2)?;
            self.d_ff = sess.alloc_buffer(ff_bytes)?;
            self.d_cu = sess.alloc_buffer(8)?;
            self.max_patches = patches;
        }
        if embeds_rows > self.max_embeds_rows {
            self.d_embeds = sess.alloc_buffer(embeds_rows * HY41_VIT_OUT_HIDDEN * 2)?;
            self.d_positions = sess.alloc_buffer(embeds_rows * 4)?;
            self.max_embeds_rows = embeds_rows;
        }
        Ok(())
    }

}

/// Runner-side vision state: lazily grown encoder scratch.
pub struct Hy41VisionState {
    scratch: VisionScratch,
}

impl Hy41VisionState {
    pub fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            scratch: VisionScratch::empty(sess)?,
        })
    }

    /// Encodes every image of the step and scatters its FP16 rows into `d_embed`
    /// `[num_tokens, 3072]` at `step_token_positions` (`-1` cells are skipped).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_and_scatter(
        &mut self,
        sess: &Session,
        weights: &Hy41VisionWeights,
        d_embed: DeviceMutPtr,
        num_tokens: i32,
        inputs: &[VisionStepInput],
        stream: OnecatStream,
    ) -> Result<()> {
        let hidden = HY41_VIT_HIDDEN;
        let scale = 1.0f32 / (HY41_VIT_HEAD_DIM as f32).sqrt();
        for vi in inputs {
            if !vi.video_frames.is_empty() {
                bail!("Hy4.1 vision: video input is not supported (image only)");
            }
            let img = vi.image.as_ref();
            if img.height % (HY41_VIT_PATCH * HY41_VIT_MERGE) != 0
                || img.width % (HY41_VIT_PATCH * HY41_VIT_MERGE) != 0
            {
                bail!(
                    "Hy4.1 vision: input image {}x{} must be a multiple of {} (smart_resize factor)",
                    img.width,
                    img.height,
                    HY41_VIT_PATCH * HY41_VIT_MERGE
                );
            }
            let gh = img.height / HY41_VIT_PATCH;
            let gw = img.width / HY41_VIT_PATCH;
            let oh = gh / HY41_VIT_MERGE;
            let ow = gw / HY41_VIT_MERGE;
            let patches = gh * gw;
            let merged = oh * ow;
            let out_rows = oh * (ow + 1);
            if patches == 0 || patches > HY41_VIT_MAX_PATCHES {
                bail!(
                    "Hy4.1 vision: {}x{} -> {patches} patches exceeds max {} (img_max_token_num=4096)",
                    img.width,
                    img.height,
                    HY41_VIT_MAX_PATCHES
                );
            }
            if vi.step_token_positions.len() != out_rows {
                bail!(
                    "Hy4.1 vision: step_token_positions len {} != rows*(cols+1) = {out_rows} for {}x{} image",
                    vi.step_token_positions.len(),
                    img.width,
                    img.height
                );
            }
            if vi.step_token_positions.iter().all(|&p| p < 0) {
                continue;
            }
            self.scratch.ensure(sess, patches, out_rows)?;
            let sc = &self.scratch;
            let m = patches as i32;
            let m2 = merged as i32;

            // 1. Pack row-major HWC patches and normalize/patchify to FP16 [N, 768]
            //    in `d_ff` (channel-first layout matches Conv2d weight flatten).
            let mut packed = Vec::with_capacity(patches * HY41_VIT_PATCH_DIM);
            onecat_vision::pack_rgb_patches(
                img,
                HY41_VIT_PATCH,
                1,
                HY41_VIT_MERGE,
                false,
                &mut packed,
            )?;
            sc.d_rgb.copy_from_host_slice(&packed, stream)?;
            ops_vision::normalize_patchify_fp16(
                &OnecatVisionPatchifyDesc {
                    src_rgb_u8: DevicePtr::from_buf(&sc.d_rgb).as_typed_ptr::<u8>(),
                    dst_fp16: sc.d_ff.as_mut_ptr(),
                    num_patches: m,
                    patch_dim: HY41_VIT_PATCH_DIM as i32,
                    mean_r: 0.5,
                    mean_g: 0.5,
                    mean_b: 0.5,
                    std_r: 0.5,
                    std_g: 0.5,
                    std_b: 0.5,
                    dst_channel_first: true,
                },
                stream,
            )?;

            // 2. Position grid interpolation (host, exact torch formula) uploaded into
            //    `d_hidden`; patch-embed GEMM accumulates on top with beta=1 (+ bias).
            let pos = hy41_pos_embed_fp16(&weights.pos_table_f32, gh, gw)?;
            sc.d_hidden.copy_from_host_slice(&pos, stream)?;
            gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: sc.d_ff.as_ptr(),
                    b: weights.patch_w.as_ptr(),
                    bias: weights.patch_b.as_ptr(),
                    c: sc.d_hidden.as_mut_ptr(),
                    m,
                    n: HY41_VIT_HIDDEN as i32,
                    k: HY41_VIT_PATCH_DIM as i32,
                    alpha: 1.0,
                    beta: 1.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;

            let cu = [0i32, m];
            sc.d_cu.copy_from_host_slice(&cu, stream)?;
            let q_bytes = patches * HY41_VIT_HIDDEN * 2;
            let q_ptr = DeviceMutPtr::from_buf_offset(&sc.d_ff, 0);
            let k_ptr = DeviceMutPtr::from_buf_offset(&sc.d_ff, q_bytes);
            let v_ptr = DeviceMutPtr::from_buf_offset(&sc.d_ff, 2 * q_bytes);
            let d_hidden = DevicePtr::from_buf(&sc.d_hidden);
            let d_normed = DevicePtr::from_buf(&sc.d_normed);
            let d_normed_mut = DeviceMutPtr::from_buf(&sc.d_normed);
            let d_ff = DevicePtr::from_buf(&sc.d_ff);

            // 3. 27 pre-LayerNorm blocks (fp16 residual, full bidirectional attention per image).
            for lw in &weights.layers {
                ops_vision::layernorm_fp16(
                    &OnecatVisionLayerNormDesc {
                        input: d_hidden.as_ptr(),
                        residual_in: std::ptr::null(),
                        gamma: lw.input_ln_w.as_ptr(),
                        beta: lw.input_ln_b.as_ptr(),
                        output: d_normed_mut.as_mut_ptr(),
                        residual_out: std::ptr::null_mut(),
                        num_tokens: m,
                        hidden_size: hidden as i32,
                        eps: HY41_VIT_EPS,
                    },
                    stream,
                )?;
                gemm_lin(sess, &lw.q, d_normed, q_ptr, m, 0.0, false, stream)?;
                gemm_lin(sess, &lw.k, d_normed, k_ptr, m, 0.0, false, stream)?;
                gemm_lin(sess, &lw.v, d_normed, v_ptr, m, 0.0, false, stream)?;
                ops_vision::varlen_sdpa_fp16(
                    &OnecatVisionSdpaDesc {
                        q: q_ptr.as_const().as_ptr(),
                        k: k_ptr.as_const().as_ptr(),
                        v: v_ptr.as_const().as_ptr(),
                        cu_seqlens: DevicePtr::from_buf(&sc.d_cu).as_typed_ptr::<i32>(),
                        output: sc.d_normed.as_mut_ptr(),
                        total_tokens: m,
                        num_images: 1,
                        num_heads: HY41_VIT_HEADS as i32,
                        head_dim: HY41_VIT_HEAD_DIM as i32,
                        softmax_scale: scale,
                    },
                    stream,
                )?;
                // o_proj residual: x += attn @ W_o^T + b_o (beta=1 fuses the residual).
                gemm_lin(
                    sess,
                    &lw.o,
                    DevicePtr::from_buf(&sc.d_normed),
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    m,
                    1.0,
                    false,
                    stream,
                )?;
                ops_vision::layernorm_fp16(
                    &OnecatVisionLayerNormDesc {
                        input: d_hidden.as_ptr(),
                        residual_in: std::ptr::null(),
                        gamma: lw.post_ln_w.as_ptr(),
                        beta: lw.post_ln_b.as_ptr(),
                        output: d_normed_mut.as_mut_ptr(),
                        residual_out: std::ptr::null_mut(),
                        num_tokens: m,
                        hidden_size: hidden as i32,
                        eps: HY41_VIT_EPS,
                    },
                    stream,
                )?;
                gemm_lin(
                    sess,
                    &lw.fc1,
                    DevicePtr::from_buf(&sc.d_normed),
                    DeviceMutPtr::from_buf(&sc.d_ff),
                    m,
                    0.0,
                    false,
                    stream,
                )?;
                // Official vLLM `HYV4VisionMLP` / HF `ACT2FN["gelu"]` use exact (erf) GELU
                // for `hidden_act="gelu"`; both encoder FFN and projector use erf.
                ops_vision::mgv_gelu_erf_fp16(
                    d_ff,
                    DeviceMutPtr::from_buf(&sc.d_ff),
                    (patches * HY41_VIT_FFN) as i64,
                    stream,
                )?;
                gemm_lin(
                    sess,
                    &lw.fc2,
                    DevicePtr::from_buf(&sc.d_ff),
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    m,
                    1.0,
                    false,
                    stream,
                )?;
            }

            // 4. Adapter: RMSNorm -> 2x2 merge -> proj.0 -> erf GELU -> proj.2 -> row map + newline.
            rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: d_hidden.as_ptr(),
                    weight: weights.perceive_norm_w.as_ptr(),
                    output: d_normed_mut.as_mut_ptr(),
                    num_tokens: m,
                    hidden_size: hidden as i32,
                    eps: HY41_VIT_EPS,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            let merged_bytes = merged * HY41_VIT_MERGE_DIM * 2;
            let merged_ptr = DeviceMutPtr::from_buf_offset(&sc.d_ff, 0);
            let mid_ptr = DeviceMutPtr::from_buf_offset(&sc.d_ff, merged_bytes);
            let cells_off = 2 * merged_bytes;
            let cells_ptr = DeviceMutPtr::from_buf_offset(&sc.d_ff, cells_off);
            let cells_bytes = merged * HY41_VIT_OUT_HIDDEN * 4;
            if cells_off + cells_bytes > sc.d_ff.len() {
                bail!("Hy4.1 vision: adapter scratch overflow");
            }
            ops_vision::hy41_vision_merge_fp16(
                d_normed,
                merged_ptr,
                gh as i32,
                gw as i32,
                hidden as i32,
                stream,
            )?;
            gemm_lin(sess, &weights.proj0, merged_ptr.as_const(), mid_ptr, m2, 0.0, false, stream)?;
            ops_vision::mgv_gelu_erf_fp16(
                mid_ptr.as_const(),
                mid_ptr,
                (merged * HY41_VIT_MERGE_DIM) as i64,
                stream,
            )?;
            gemm_lin(sess, &weights.proj2, mid_ptr.as_const(), cells_ptr, m2, 0.0, true, stream)?;
            ops_vision::hy41_vision_rowmap_newline_fp16(
                cells_ptr.as_const(),
                weights.image_newline,
                DeviceMutPtr::from_buf(&sc.d_embeds),
                oh as i32,
                ow as i32,
                HY41_VIT_OUT_HIDDEN as i32,
                stream,
            )?;
            sc.d_positions
                .copy_from_host_slice(&vi.step_token_positions, stream)?;
            ops_vision::scatter_embed_fp16(
                DevicePtr::from_buf(&sc.d_embeds),
                DevicePtr::from_buf(&sc.d_positions),
                d_embed,
                out_rows as i32,
                num_tokens,
                HY41_VIT_OUT_HIDDEN as i32,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Manual GPU parity driver: loads rank0 of a vision pack and dumps the projected image
    /// rows (FP16 raw) for a pre-resized RGB file. Compare with `scripts/1catrt/vision_ref.py`.
    ///   ONECAT_HY41_PACK_DIR=/path/pack-tp4-vision     ///   ONECAT_HY41_RGB=/path/rgb.u8 ONECAT_HY41_RGB_WH=96,64     ///   ONECAT_HY41_ROWS_OUT=/path/rows_f16.bin     ///   cargo test -p onecat-models --lib hy41_flash::vision -- --ignored --nocapture
    #[test]
    #[ignore = "manual GPU driver: needs ONECAT_HY41_PACK_DIR/RGB/RGB_WH/ROWS_OUT"]
    fn dump_vision_rows_from_pack() {
        use std::sync::Arc;
        use onecat_weights::{LoadOptions, WeightArena};

        let pack = std::env::var("ONECAT_HY41_PACK_DIR").expect("ONECAT_HY41_PACK_DIR");
        let rgb_path = std::env::var("ONECAT_HY41_RGB").expect("ONECAT_HY41_RGB");
        let wh = std::env::var("ONECAT_HY41_RGB_WH").expect("ONECAT_HY41_RGB_WH");
        let out_path = std::env::var("ONECAT_HY41_ROWS_OUT").expect("ONECAT_HY41_ROWS_OUT");
        let device: i32 = std::env::var("ONECAT_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let (w, h) = wh.split_once(',').expect("WH=W,H");
        let (w, h): (usize, usize) = (w.trim().parse().unwrap(), h.trim().parse().unwrap());
        let rgb = std::fs::read(&rgb_path).expect("rgb file");
        let img = onecat_vision::RgbImage::new(w, h, rgb).expect("rgb dims");
        let rows = (h / 32) * (w / 32 + 1);
        let tp: usize = std::env::var("ONECAT_HY41_TP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let rank: usize = std::env::var("ONECAT_HY41_RANK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let sess = Session::new(device).expect("session");
        let stream = sess.compute_stream();
        let arena = WeightArena::load_rank(
            &sess,
            None,
            std::path::Path::new(&pack),
            rank,
            tp,
            &LoadOptions::default(),
        )
        .expect("load pack");
        let weights = bind_vision_weights(&arena, stream)
            .expect("bind vision")
            .expect("pack has vit.* weights");
        let mut state = Hy41VisionState::new(&sess).expect("vision state");
        let d_embed = sess
            .alloc_zeroed(rows * HY41_VIT_OUT_HIDDEN * 2, stream)
            .expect("embed buf");
        let vi = VisionStepInput {
            image: Arc::new(img),
            video_frames: Vec::new(),
            content_hash: 1,
            grid_thw: Some([1, (h / 32) as i32, (w / 32) as i32]),
            step_token_positions: (0..rows as i32).collect(),
        };
        state
            .encode_and_scatter(
                &sess,
                &weights,
                DeviceMutPtr::from_buf(&d_embed),
                rows as i32,
                &[vi],
                stream,
            )
            .expect("encode");
        onecat_ops::mem::stream_sync(stream).expect("sync");
        let bits: Vec<u16> = onecat_ops::mem::read_device_vec(
            DevicePtr::from_buf(&d_embed),
            rows * HY41_VIT_OUT_HIDDEN,
            stream,
        )
        .expect("d2h rows");
        let mut raw = Vec::with_capacity(bits.len() * 2);
        for b in bits {
            raw.extend_from_slice(&b.to_le_bytes());
        }
        std::fs::write(&out_path, &raw).expect("write rows");
        std::fs::write(
            format!("{out_path}.json"),
            format!(
                "{{\"rows\":{rows},\"hidden\":{HY41_VIT_OUT_HIDDEN},\"width\":{w},\"height\":{h},\"dtype\":\"f16\"}}"
            ),
        )
        .expect("write meta");
        println!("wrote {rows}x{HY41_VIT_OUT_HIDDEN} f16 rows to {out_path}");
    }

    #[test]
    fn pos_embed_shape_and_edge_clamp() {
        // Linear ramp table: interpolating a linear field is exact at interior points.
        let mut table = vec![0f32; HY41_VIT_POS_ROWS * HY41_VIT_HIDDEN];
        for r in 0..HY41_VIT_POS_EDGE {
            for c in 0..HY41_VIT_POS_EDGE {
                let row = &mut table[(1 + r * HY41_VIT_POS_EDGE + c) * HY41_VIT_HIDDEN
                    ..(2 + r * HY41_VIT_POS_EDGE + c) * HY41_VIT_HIDDEN];
                row[0] = r as f32;
                row[1] = c as f32;
            }
        }
        for (gh, gw) in [
            (4usize, 4usize),
            (2, 3),
            (128, 128),
            (16, 128),
            (178, 82),
            (82, 178),
        ] {
            let out = hy41_pos_embed_fp16(&table, gh, gw).unwrap();
            assert_eq!(out.len(), gh * gw * HY41_VIT_HIDDEN);
            // Coordinates stay within the table range.
            for p in 0..gh * gw {
                let y = f16_to_f32(out[p * HY41_VIT_HIDDEN]);
                let x = f16_to_f32(out[p * HY41_VIT_HIDDEN + 1]);
                assert!((0.0..=127.0).contains(&y), "y={y}");
                assert!((0.0..=127.0).contains(&x), "x={x}");
            }
            if gh == HY41_VIT_POS_EDGE && gw == HY41_VIT_POS_EDGE {
                // Torch keeps the full 128x128 grid identical to the learned table.
                for p in 0..gh * gw {
                    assert_eq!(f16_to_f32(out[p * HY41_VIT_HIDDEN]), (p / gw) as f32);
                    assert_eq!(f16_to_f32(out[p * HY41_VIT_HIDDEN + 1]), (p % gw) as f32);
                }
            }
            // Interior point of a linear field equals the scaled coordinate.
            if gh >= 4 && gw >= 4 {
                let sy = if gh == HY41_VIT_POS_EDGE {
                    1.0f32
                } else {
                    (1.0f64 / ((gh as f64 + 0.1) / 128.0)) as f32
                };
                let p = 2 * gw + 2;
                let y = f16_to_f32(out[p * HY41_VIT_HIDDEN]);
                let expect = (sy * 2.5 - 0.5).max(0.0);
                assert!((y - expect).abs() < 0.05, "gh={gh} gw={gw} y={y} expect={expect}");
            }
        }
    }
}
