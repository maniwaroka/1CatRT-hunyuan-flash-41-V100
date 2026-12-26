// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Hy4.1-flash hybrid packer: lossless GGML type-40 NVFP4 expert
// slot -> 1CatRT planar `nvfp4_raw` layout conversion and TP-sharded `.1cw` emission.

use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use tracing::info;

#[cfg(test)]
use crate::pack_ops::fp8_e4m3_to_f32;
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::qpn2_prepack_nvfp4;

/// Expert gate/up/down matrices are square over the latent MoE width (1536).
pub(crate) const EXPERT_DIM: usize = 1536;
/// Values per GGML type-40 NVFP4 block.
pub(crate) const EXPERT_BLOCK_VALUES: usize = 64;
/// GGML type-40 block size in bytes: 4 UE4M3 scales + 32 E2M1 code bytes.
pub(crate) const EXPERT_BLOCK_BYTES: usize = 36;
/// Blocks per expert row along K = 1536.
pub(crate) const EXPERT_BLOCKS_PER_ROW: usize = EXPERT_DIM / EXPERT_BLOCK_VALUES;
/// Bytes of one 1536x1536 NVFP4 matrix.
pub(crate) const EXPERT_MATRIX_BYTES: usize =
    EXPERT_DIM * EXPERT_BLOCKS_PER_ROW * EXPERT_BLOCK_BYTES;
/// Bytes of one expert slot: gate + up + down matrices + four f32 tail scalars.
pub(crate) const EXPERT_SLOT_BYTES: usize = 3 * EXPERT_MATRIX_BYTES + 16;
/// Experts per MoE layer.
pub(crate) const EXPERTS_PER_LAYER: usize = 512;

/// Manifest layout string for expert packed codes/scales (`nvfp4_qpn2` when prepacked).
#[inline]
pub(crate) fn expert_layout(prepack_qpn2: bool) -> &'static str {
    if prepack_qpn2 {
        "nvfp4_qpn2"
    } else {
        "nvfp4_raw"
    }
}

/// Configuration detected from `experts_quantized.json` (validated against the binary pack).
#[derive(Debug, Clone)]
pub(crate) struct ExpertsSpec {
    pub(crate) layers: usize,
    pub(crate) experts_per_layer: usize,
    pub(crate) slot_bytes: usize,
}

pub(crate) fn parse_experts_manifest(path: &Path, expected_layers: usize) -> Result<ExpertsSpec> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read '{}'", path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse '{}'", path.display()))?;
    let layers = root
        .get("layers")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(0);
    let experts_per_layer = root
        .get("experts_per_layer")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(0);
    let slot_bytes = root
        .get("slot_bytes")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(0);
    if slot_bytes != EXPERT_SLOT_BYTES {
        bail!(
            "experts manifest slot_bytes={slot_bytes} != expected {EXPERT_SLOT_BYTES}"
        );
    }
    if layers != expected_layers {
        bail!("experts manifest layers={layers} != expected {expected_layers}");
    }
    if experts_per_layer != EXPERTS_PER_LAYER {
        bail!(
            "experts manifest experts_per_layer={experts_per_layer} != expected {EXPERTS_PER_LAYER}"
        );
    }
    Ok(ExpertsSpec {
        layers,
        experts_per_layer,
        slot_bytes,
    })
}

#[inline]
fn read_f32_le(slot: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([
        slot[off],
        slot[off + 1],
        slot[off + 2],
        slot[off + 3],
    ])
}

/// Reorders one 16-value GGML NVFP4 code sub-block (8 bytes: low nibbles = values 0..7,
/// high nibbles = values 8..15) into 1CatRT planar packed bytes (consecutive element pairs).
#[inline]
pub(crate) fn permute_codes_subblock(src: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for t in 0..4 {
        let b0 = src[2 * t];
        let b1 = src[2 * t + 1];
        out[t] = (b0 & 0x0F) | ((b1 & 0x0F) << 4);
        out[4 + t] = (b0 >> 4) | (b1 & 0xF0);
    }
    out
}

/// Converts one 36-byte GGML type-40 block into 32 planar code bytes + the 4 unchanged
/// UE4M3 scale bytes (exact copy; gate/up matrix scales are carried separately).
#[inline]
pub(crate) fn convert_ggml_block(src: &[u8; EXPERT_BLOCK_BYTES]) -> ([u8; 32], [u8; 4]) {
    let mut codes = [0u8; 32];
    for sub in 0..4 {
        let dst = permute_codes_subblock(&src[4 + sub * 8..4 + sub * 8 + 8]);
        codes[sub * 8..sub * 8 + 8].copy_from_slice(&dst);
    }
    let scales = [src[0], src[1], src[2], src[3]];
    (codes, scales)
}

/// Converts a rectangular block region of one NVFP4 matrix into planar `codes` and `scales`.
///
/// `src` is GGML type-40 row-major `[EXPERT_DIM, EXPERT_BLOCKS_PER_ROW * 36]`.
/// `rows [row_start..row_start+row_count)` and `blocks [block_start..block_start+block_count)`
/// are extracted in row-major order, matching the Qwen4 `nvfp4_raw` layout.
pub(crate) fn convert_matrix_region(
    src: &[u8],
    row_start: usize,
    row_count: usize,
    block_start: usize,
    block_count: usize,
    dst_codes: &mut Vec<u8>,
    dst_scales: &mut Vec<u8>,
) -> Result<()> {
    if src.len() != EXPERT_MATRIX_BYTES {
        bail!(
            "NVFP4 matrix source len {} != expected {EXPERT_MATRIX_BYTES}",
            src.len()
        );
    }
    if row_start + row_count > EXPERT_DIM || block_start + block_count > EXPERT_BLOCKS_PER_ROW {
        bail!(
            "NVFP4 matrix region out of bounds: rows [{row_start}..+{row_count}), blocks [{block_start}..+{block_count})"
        );
    }
    let src_row_bytes = EXPERT_BLOCKS_PER_ROW * EXPERT_BLOCK_BYTES;
    dst_codes.reserve(row_count * block_count * 32);
    dst_scales.reserve(row_count * block_count * 4);
    for r in row_start..row_start + row_count {
        let row_base = r * src_row_bytes;
        for b in block_start..block_start + block_count {
            let off = row_base + b * EXPERT_BLOCK_BYTES;
            let mut block = [0u8; EXPERT_BLOCK_BYTES];
            block.copy_from_slice(&src[off..off + EXPERT_BLOCK_BYTES]);
            let (codes, scales) = convert_ggml_block(&block);
            dst_codes.extend_from_slice(&codes);
            dst_scales.extend_from_slice(&scales);
        }
    }
    Ok(())
}

/// Per-rank planar buffers for one MoE layer.
pub(crate) struct RankLayerBuffers {
    pub(crate) w13_codes: Vec<u8>,
    pub(crate) w13_scales: Vec<u8>,
    pub(crate) w13_gate_gscales: Vec<f32>,
    pub(crate) w13_up_gscales: Vec<f32>,
    pub(crate) w2_codes: Vec<u8>,
    pub(crate) w2_scales: Vec<u8>,
    pub(crate) w2_gscales: Vec<f32>,
}

impl RankLayerBuffers {
    pub(crate) fn for_experts(num_experts: usize, tp: usize) -> Self {
        let inter_local = EXPERT_DIM / tp;
        let w13_rows = num_experts * 2 * inter_local;
        let w2_rows = num_experts * EXPERT_DIM;
        Self {
            w13_codes: Vec::with_capacity(w13_rows * (EXPERT_DIM / 2)),
            w13_scales: Vec::with_capacity(w13_rows * (EXPERT_DIM / 16)),
            w13_gate_gscales: Vec::with_capacity(num_experts),
            w13_up_gscales: Vec::with_capacity(num_experts),
            w2_codes: Vec::with_capacity(w2_rows * (inter_local / 2)),
            w2_scales: Vec::with_capacity(w2_rows * (inter_local / 16)),
            w2_gscales: Vec::with_capacity(num_experts),
        }
    }

    fn append(&mut self, other: RankLayerBuffers) {
        self.w13_codes.extend_from_slice(&other.w13_codes);
        self.w13_scales.extend_from_slice(&other.w13_scales);
        self.w13_gate_gscales
            .extend_from_slice(&other.w13_gate_gscales);
        self.w13_up_gscales.extend_from_slice(&other.w13_up_gscales);
        self.w2_codes.extend_from_slice(&other.w2_codes);
        self.w2_scales.extend_from_slice(&other.w2_scales);
        self.w2_gscales.extend_from_slice(&other.w2_gscales);
    }
}

/// Converts one expert slot into `rank`'s shard of the latent MoE gate/up/down matrices.
///
/// With `prepack_qpn2 = false` the planar `nvfp4_raw` buffers are appended directly.
/// With `prepack_qpn2 = true` each expert's per-rank w13 (`n=2*I_local, k=1536`) and
/// w2 (`n=1536, k=I_local`) matrices are prepacked with [`qpn2_prepack_nvfp4`] (same
/// per-expert tiling as Qwen4/Muse) before appending; sizes are identical.
pub(crate) fn convert_slot_for_rank(
    slot: &[u8],
    rank: usize,
    tp: usize,
    prepack_qpn2: bool,
    out: &mut RankLayerBuffers,
) -> Result<()> {
    if slot.len() != EXPERT_SLOT_BYTES {
        bail!(
            "expert slot len {} != expected {EXPERT_SLOT_BYTES}",
            slot.len()
        );
    }
    if !EXPERT_DIM.is_multiple_of(tp) {
        bail!("expert dim {EXPERT_DIM} not divisible by tp={tp}");
    }
    let inter_local = EXPERT_DIM / tp;
    if !inter_local.is_multiple_of(EXPERT_BLOCK_VALUES) {
        bail!(
            "per-rank expert intermediate {inter_local} not divisible by {EXPERT_BLOCK_VALUES}"
        );
    }
    let gate = &slot[0..EXPERT_MATRIX_BYTES];
    let up = &slot[EXPERT_MATRIX_BYTES..2 * EXPERT_MATRIX_BYTES];
    let down = &slot[2 * EXPERT_MATRIX_BYTES..3 * EXPERT_MATRIX_BYTES];
    let tail = 3 * EXPERT_MATRIX_BYTES;
    let sg = read_f32_le(slot, tail);
    let su = read_f32_le(slot, tail + 4);
    let sd = read_f32_le(slot, tail + 8);
    // Gate and up block-scale bytes are preserved verbatim; their separate f32 matrix
    // scales are emitted as `w13.weight_scale_2` (gate) and `w13.weight_scale_2_up` (up).
    let row_start = rank * inter_local;
    let blocks_per_rank = inter_local / EXPERT_BLOCK_VALUES;
    if prepack_qpn2 {
        let mut raw_w13_codes = Vec::with_capacity(2 * inter_local * (EXPERT_DIM / 2));
        let mut raw_w13_scales = Vec::with_capacity(2 * inter_local * (EXPERT_DIM / 16));
        convert_matrix_region(
            gate,
            row_start,
            inter_local,
            0,
            EXPERT_BLOCKS_PER_ROW,
            &mut raw_w13_codes,
            &mut raw_w13_scales,
        )?;
        convert_matrix_region(
            up,
            row_start,
            inter_local,
            0,
            EXPERT_BLOCKS_PER_ROW,
            &mut raw_w13_codes,
            &mut raw_w13_scales,
        )?;
        let (w13_codes, w13_scales) =
            qpn2_prepack_nvfp4(&raw_w13_codes, &raw_w13_scales, 2 * inter_local, EXPERT_DIM)?;
        out.w13_codes.extend_from_slice(&w13_codes);
        out.w13_scales.extend_from_slice(&w13_scales);

        let mut raw_w2_codes = Vec::with_capacity(EXPERT_DIM * (inter_local / 2));
        let mut raw_w2_scales = Vec::with_capacity(EXPERT_DIM * (inter_local / 16));
        convert_matrix_region(
            down,
            0,
            EXPERT_DIM,
            rank * blocks_per_rank,
            blocks_per_rank,
            &mut raw_w2_codes,
            &mut raw_w2_scales,
        )?;
        let (w2_codes, w2_scales) =
            qpn2_prepack_nvfp4(&raw_w2_codes, &raw_w2_scales, EXPERT_DIM, inter_local)?;
        out.w2_codes.extend_from_slice(&w2_codes);
        out.w2_scales.extend_from_slice(&w2_scales);
    } else {
        convert_matrix_region(
            gate,
            row_start,
            inter_local,
            0,
            EXPERT_BLOCKS_PER_ROW,
            &mut out.w13_codes,
            &mut out.w13_scales,
        )?;
        convert_matrix_region(
            up,
            row_start,
            inter_local,
            0,
            EXPERT_BLOCKS_PER_ROW,
            &mut out.w13_codes,
            &mut out.w13_scales,
        )?;
        convert_matrix_region(
            down,
            0,
            EXPERT_DIM,
            rank * blocks_per_rank,
            blocks_per_rank,
            &mut out.w2_codes,
            &mut out.w2_scales,
        )?;
    }
    out.w13_gate_gscales.push(sg);
    out.w13_up_gscales.push(su);
    out.w2_gscales.push(sd);
    Ok(())
}

fn convert_slot_chunk_rank(
    slots: &[u8],
    rank: usize,
    tp: usize,
    prepack_qpn2: bool,
) -> Result<RankLayerBuffers> {
    if slots.len() % EXPERT_SLOT_BYTES != 0 {
        bail!(
            "expert chunk byte len {} not a multiple of slot size {EXPERT_SLOT_BYTES}",
            slots.len()
        );
    }
    let count = slots.len() / EXPERT_SLOT_BYTES;
    let mut out = RankLayerBuffers::for_experts(count, tp);
    for e in 0..count {
        let slot = &slots[e * EXPERT_SLOT_BYTES..(e + 1) * EXPERT_SLOT_BYTES];
        convert_slot_for_rank(slot, rank, tp, prepack_qpn2, &mut out)?;
    }
    Ok(out)
}

fn choose_subworkers(workers: usize, tp: usize) -> usize {
    let desired = if workers == 0 {
        (32 / tp.max(1)).max(1)
    } else {
        (workers / tp.max(1)).max(1)
    };
    for cand in [16usize, 8, 4, 2] {
        if cand <= desired && 64 % cand == 0 {
            return cand;
        }
    }
    1
}

fn emit_expert_layer(
    writers: &mut [OnecwWriter],
    layer: usize,
    tp: usize,
    bufs: &[RankLayerBuffers],
    prepack_qpn2: bool,
) -> Result<()> {
    let inter_local = EXPERT_DIM / tp;
    let prefix = format!("model.layers.{layer}.mlp.experts");
    let w13_codes_name = format!("{prefix}.w13.weight_packed");
    let w13_scales_name = format!("{prefix}.w13.weight_scale");
    let w13_gate_g_name = format!("{prefix}.w13.weight_scale_2");
    let w13_up_g_name = format!("{prefix}.w13.weight_scale_2_up");
    let w2_codes_name = format!("{prefix}.w2.weight_packed");
    let w2_scales_name = format!("{prefix}.w2.weight_scale");
    let w2_g_name = format!("{prefix}.w2.weight_scale_2");
    let layout = expert_layout(prepack_qpn2);
    let w13_codes_shape = vec![
        EXPERTS_PER_LAYER as i64,
        (2 * inter_local) as i64,
        (EXPERT_DIM / 2) as i64,
    ];
    let w13_scales_shape = vec![
        EXPERTS_PER_LAYER as i64,
        (2 * inter_local) as i64,
        (EXPERT_DIM / 16) as i64,
    ];
    let w2_codes_shape = vec![
        EXPERTS_PER_LAYER as i64,
        EXPERT_DIM as i64,
        (inter_local / 2) as i64,
    ];
    let w2_scales_shape = vec![
        EXPERTS_PER_LAYER as i64,
        EXPERT_DIM as i64,
        (inter_local / 16) as i64,
    ];
    for (rank, b) in bufs.iter().enumerate() {
        let w = &mut writers[rank];
        let pack_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes
        };
        let w13_gate_g = pack_f32(&b.w13_gate_gscales);
        let w13_up_g = pack_f32(&b.w13_up_gscales);
        let w2_g = pack_f32(&b.w2_gscales);
        w.add_tensor(
            w13_codes_name.clone(),
            Some(&b.w13_codes),
            "nvfp4_e2m1",
            layout,
            w13_codes_shape.clone(),
            b.w13_codes.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            w13_scales_name.clone(),
            Some(&b.w13_scales),
            "fp8_e4m3",
            layout,
            w13_scales_shape.clone(),
            b.w13_scales.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            w13_gate_g_name.clone(),
            Some(&w13_gate_g),
            "fp32",
            "row_major",
            vec![EXPERTS_PER_LAYER as i64],
            w13_gate_g.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            w13_up_g_name.clone(),
            Some(&w13_up_g),
            "fp32",
            "row_major",
            vec![EXPERTS_PER_LAYER as i64],
            w13_up_g.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            w2_codes_name.clone(),
            Some(&b.w2_codes),
            "nvfp4_e2m1",
            layout,
            w2_codes_shape.clone(),
            b.w2_codes.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            w2_scales_name.clone(),
            Some(&b.w2_scales),
            "fp8_e4m3",
            layout,
            w2_scales_shape.clone(),
            b.w2_scales.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            w2_g_name.clone(),
            Some(&w2_g),
            "fp32",
            "row_major",
            vec![EXPERTS_PER_LAYER as i64],
            w2_g.len() as u64,
            false,
            1.0,
            false,
        )?;
    }
    Ok(())
}

/// Emits all routed-expert layers (layers 1..=41) as TP-sharded `nvfp4_raw` tensors.
pub(crate) fn emit_experts_sharded(
    writers: &mut [OnecwWriter],
    experts_path: &Path,
    manifest_path: &Path,
    sparse_layers: &[usize],
    workers: usize,
    prepack_qpn2: bool,
) -> Result<usize> {
    let tp = writers.len();
    let spec = parse_experts_manifest(manifest_path, sparse_layers.len())?;
    let file = File::open(experts_path)
        .with_context(|| format!("failed to open '{}'", experts_path.display()))?;
    let file_len = file.metadata()?.len();
    let expected_slots = spec.layers * spec.experts_per_layer;
    let expected_bytes = expected_slots as u64 * spec.slot_bytes as u64;
    if file_len != expected_bytes {
        bail!(
            "experts.nvfp4.bin size {file_len} != expected {expected_bytes} ({expected_slots} slots x {} B)",
            spec.slot_bytes
        );
    }
    if sparse_layers != (1..=spec.layers).collect::<Vec<_>>().as_slice() {
        bail!(
            "unsupported sparse layer schedule {sparse_layers:?}: expected contiguous 1..={}",
            spec.layers
        );
    }
    if !EXPERT_DIM.is_multiple_of(tp) {
        bail!("expert dim {EXPERT_DIM} not divisible by tp={tp}");
    }
    let chunk_experts = 64usize.min(spec.experts_per_layer);
    if !spec.experts_per_layer.is_multiple_of(chunk_experts) {
        bail!(
            "experts_per_layer {} not divisible by chunk {chunk_experts}",
            spec.experts_per_layer
        );
    }
    let subworkers = choose_subworkers(workers, tp);
    let per_sub = chunk_experts / subworkers;
    let chunk_raw_bytes = chunk_experts * EXPERT_SLOT_BYTES;
    let mut raw = vec![0u8; chunk_raw_bytes];
    let mut emitted_tensors = 0usize;
    let t0 = Instant::now();

    for (layer_idx, &layer) in sparse_layers.iter().enumerate() {
        let slot_base = layer_idx * spec.experts_per_layer;
        let mut layers: Vec<RankLayerBuffers> = (0..tp)
            .map(|_| RankLayerBuffers::for_experts(spec.experts_per_layer, tp))
            .collect();
        for chunk_start in (0..spec.experts_per_layer).step_by(chunk_experts) {
            let off = (slot_base + chunk_start) as u64 * spec.slot_bytes as u64;
            file.read_exact_at(&mut raw, off)
                .with_context(|| format!("failed to read experts chunk layer={layer} expert={chunk_start}"))?;
            let raw_ref: &[u8] = &raw;
            let collected: Vec<RankLayerBuffers> = std::thread::scope(|scope| -> Result<_> {
                let mut handles = Vec::with_capacity(tp * subworkers);
                for rank in 0..tp {
                    for sub in 0..subworkers {
                        let e0 = sub * per_sub;
                        let e1 = e0 + per_sub;
                        let slice = &raw_ref[e0 * EXPERT_SLOT_BYTES..e1 * EXPERT_SLOT_BYTES];
                        handles.push(scope.spawn(move || {
                            convert_slot_chunk_rank(slice, rank, tp, prepack_qpn2)
                        }));
                    }
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("expert NVFP4 worker thread panicked"))??,
                    );
                }
                Ok(out)
            })?;
            // Spawn order is rank-major then sub-chunk, so appending per rank preserves expert order.
            let mut iter = collected.into_iter();
            for (rank, acc) in layers.iter_mut().enumerate() {
                for _ in 0..subworkers {
                    let part = iter.next().ok_or_else(|| {
                        anyhow::anyhow!("missing converted expert sub-chunk for rank {rank}")
                    })?;
                    acc.append(part);
                }
            }
        }
        emit_expert_layer(writers, layer, tp, &layers, prepack_qpn2)?;
        emitted_tensors += 7;
        info!(
            layer,
            experts = spec.experts_per_layer,
            tp,
            elapsed_s = t0.elapsed().as_secs_f64(),
            "packed Hy4.1 NVFP4 expert layer"
        );
    }
    Ok(emitted_tensors)
}

/// Reference decode of one planar NVFP4 block (`32 code bytes`, `4 UE4M3 scale bytes`) to f32,
/// used by unit tests to verify lossless conversion.
#[cfg(test)]
pub(crate) fn decode_planar_block(codes: &[u8], scales: &[u8], gs: f32) -> [f32; 64] {
    let mut out = [0f32; 64];
    for (g, &sb) in scales.iter().enumerate() {
        let sc = fp8_e4m3_to_f32(sb);
        for j in 0..8 {
            let byte = codes[g * 8 + j];
            out[g * 16 + 2 * j] =
                crate::pack_ops::NVFP4_E2M1_LUT[(byte & 0x0F) as usize] * sc * gs;
            out[g * 16 + 2 * j + 1] =
                crate::pack_ops::NVFP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize] * sc * gs;
        }
    }
    out
}

/// Reference decode of one GGML type-40 block to f32 (for roundtrip tests).
#[cfg(test)]
pub(crate) fn decode_ggml_block(src: &[u8; EXPERT_BLOCK_BYTES], gs: f32) -> [f32; 64] {
    let mut out = [0f32; 64];
    for (g, &sb) in src[0..4].iter().enumerate() {
        let sc = fp8_e4m3_to_f32(sb);
        let mut vals = [0f32; 16];
        for (b, &byte) in src[4 + g * 8..4 + g * 8 + 8].iter().enumerate() {
            vals[b] = crate::pack_ops::NVFP4_E2M1_LUT[(byte & 0x0F) as usize] * sc * gs;
            vals[8 + b] =
                crate::pack_ops::NVFP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize] * sc * gs;
        }
        out[g * 16..g * 16 + 16].copy_from_slice(&vals);
    }
    out
}
