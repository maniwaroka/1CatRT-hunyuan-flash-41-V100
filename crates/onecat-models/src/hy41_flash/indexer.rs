// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash M1.5 Compressed IndexPool wiring (DSA sparse attention >2048).
//
// Exact reference math (`hy_v4_flash.py::_indexpool_mask`):
//   ik   = rms_norm(cur @ token_key_projection^T, token_key_norm, eps)       [T,128]
//   iv   = ik @ key_value_projection^T ; ig = ik @ key_gate_projection^T     [T,128]
//   per completed 4-token group p:
//       probs  = softmax(ig[4p:4p+4] + intra_group_ape, dim=token)
//       pooled = rms_norm(sum_t probs_t * iv_t, key_norm, eps)
//       pooled = interleaved_rope(pooled, pos = 4p, theta_dsa) (last 64 dims)
//   iq   = rope_tail64(qr @ query_projection^T, positions, theta_dsa)        [T,16,128]
//   hw   = (cur @ head_weight_projection^T) / sqrt(128*16)                   [T,16]
//   score[t,p] = sum_h relu(iq[t,h] . pooled[p]) * hw[t,h]
//   select top min(511, pos/4) causal pools + own tail group -> sorted absolute token positions.
//
// State is persistent across steps (`IndexerState`): completed pools live in `d_idx_pooled`
// per DSA layer and the incomplete 4-token group's `ik` rows in `d_idx_tail_ik`.

use anyhow::{Result, bail};
use onecat_ops::hy41_indexer::{
    indexer_pool_fp16, indexer_score_hmma_fp16, indexer_select_fp16,
};
use onecat_ops::mla::rope_apply_tail64_fp16;
use onecat_ops::norm_hc::rms_norm_fp16;
use onecat_ops::tensor::tensor_slice_copy_fp16;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatHy41IndexerPoolDesc, OnecatHy41IndexerScoreHmmaDesc,
    OnecatHy41IndexerSelectDesc, OnecatRmsNormDesc, OnecatRopeTailDesc, OnecatSliceCopyDesc,
    OnecatStream, Session,
};

use super::Hy41FlashRank;
use super::types::{
    HY41_DSA_LAYERS, HY41_HIDDEN, HY41_INDEX_HEAD_DIM, HY41_INDEX_HEADS, HY41_INDEX_HW_SCALE,
    HY41_INDEX_KPOOL, HY41_INDEX_MAX_SEL, HY41_INDEX_N_TOP_POOL, HY41_INDEX_QR_DIM,
    indexer_tile_rows,
};

/// Index of `layer` among the 12 DSA layers (`d_idx_pooled` / `d_idx_tail_ik` first axis).
#[inline]
pub(super) fn dsa_slot(layer: usize) -> usize {
    HY41_DSA_LAYERS
        .iter()
        .position(|&l| l == layer)
        .unwrap_or_else(|| panic!("layer {layer} is not a DSA layer"))
}

impl Hy41FlashRank {
    #[inline]
    fn indexer_bank_for_seq(&self, seq_idx: usize) -> Result<usize> {
        let slot = self
            .step_meta
            .state_slots
            .get(seq_idx)
            .copied()
            .unwrap_or(-1);
        self.indexer_bank_for_slot(slot).ok_or_else(|| {
            anyhow::anyhow!(
                "Hy4.1 IndexPool: sequence {seq_idx} active slot {slot} has no bound bank"
            )
        })
    }

    /// Advances the per-layer IndexPool state for the current chunk: normalizes the chunk's
    /// token keys, appends the buffered tail rows, pools every newly completed 4-token group
    /// into `d_idx_pooled[slot]`, and stores the remaining incomplete-group rows as the new tail.
    ///
    /// Called for every DSA layer on every forward when the IndexPool is enabled (even while
    /// `seq_len <= 2048`, so later chunks/decodes have complete history). Host state is committed
    /// by `forward_impl` only after the whole forward succeeds.
    pub(super) fn indexer_pool_update(
        &mut self,
        sess: &Session,
        il: usize,
        seq_idx: usize,
        q_start: usize,
        num_tokens: usize,
        d_normed: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let bank = self.indexer_bank_for_seq(seq_idx)?;
        // DFly verify rollback snapshots: pre-chunk tail rows, then the chunk's normalized ik rows.
        self.dfly_capture_pool_pre(il, bank, seq_idx, stream)?;
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("IndexPool buffers missing on layer {il}"))?;
        let iw = self.weights.layers[il]
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("IndexPool weights missing on DSA layer {il}"))?;
        let iw = *iw;
        let slot = dsa_slot(il);
        let base = *self.indexer_banks.get(bank).ok_or_else(|| {
            anyhow::anyhow!("Hy4.1 IndexPool: bank {bank} out of range for layer {il}")
        })?;
        let t = num_tokens as i32;
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();
        let hd = HY41_INDEX_HEAD_DIM;
        let d_normed_seq = d_normed.byte_add(q_start * HY41_HIDDEN * 2);

        // 1. ik_raw = cur @ token_key_projection^T -> rms_norm(token_key_norm) -> [T, 128].
        iw.token_key_proj.forward(
            sess,
            d_normed_seq,
            DeviceMutPtr::from_buf(&ib.d_idx_ik_raw),
            t,
            ws,
            ws_bytes,
            stream,
        )?;
        rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: ib.d_idx_ik_raw.as_ptr(),
                weight: iw.token_key_norm.as_ptr(),
                output: ib.d_idx_ik_norm.as_mut_ptr(),
                num_tokens: t,
                hidden_size: hd as i32,
                eps: self.dims.eps,
                ..Default::default()
            },
            stream,
        )?;
        self.dfly_capture_pool_ik(il, seq_idx, num_tokens, stream)?;

        // 2. ext = [old tail rows (tail_count) ; current chunk ik rows (T)] -> [total, 128].
        let tail_count = base.tail_count;
        let total = tail_count + num_tokens;
        let groups = total / HY41_INDEX_KPOOL;
        let rem = total % HY41_INDEX_KPOOL;
        if base.n_pools + groups > ib.max_pools {
            bail!(
                "Hy4.1 IndexPool: pool overflow on layer {il} (n_pools={} + groups={groups} > max_pools={})",
                base.n_pools,
                ib.max_pools
            );
        }
        let ext_stride = hd * 2;
        let tail_base_off = ib.tail_layer_offset_bytes(bank, slot);
        let pooled_layer_off = ib.pooled_layer_offset_bytes(bank, slot);
        if tail_count > 0 {
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: DevicePtr::from_buf_offset(&ib.d_idx_tail_ik, tail_base_off).as_ptr(),
                    dst: ib.d_idx_ik_ext.as_mut_ptr(),
                    num_rows: tail_count as i32,
                    copy_cols: hd as i32,
                    src_stride: hd as i32,
                    src_col_off: 0,
                    dst_stride: hd as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
        }
        tensor_slice_copy_fp16(
            &OnecatSliceCopyDesc {
                src: ib.d_idx_ik_norm.as_ptr(),
                dst: DeviceMutPtr::from_buf_offset(&ib.d_idx_ik_ext, tail_count * ext_stride)
                    .as_mut_ptr(),
                num_rows: t,
                copy_cols: hd as i32,
                src_stride: hd as i32,
                src_col_off: 0,
                dst_stride: hd as i32,
                dst_col_off: 0,
            },
            stream,
        )?;

        // 3. Pooled keys for the G newly completed groups (RoPE position = 4*(n_pools+g)).
        if groups > 0 {
            let pool_start = base.n_pools;
            let pooled_off = pooled_layer_off + pool_start * hd * 2;
            indexer_pool_fp16(
                &OnecatHy41IndexerPoolDesc {
                    ik: ib.d_idx_ik_ext.as_ptr(),
                    w_value: iw.key_value_proj.as_typed_ptr::<f32>(),
                    w_gate: iw.key_gate_proj.as_typed_ptr::<f32>(),
                    intra_group_ape: iw.intra_group_ape.as_typed_ptr::<f32>(),
                    key_norm: iw.key_norm.as_typed_ptr::<f32>(),
                    cos_sin_cache: self.bufs.rope_cache_dsa.as_ptr().cast::<f32>(),
                    pooled: DeviceMutPtr::from_buf_offset(&ib.d_idx_pooled, pooled_off)
                        .as_mut_ptr(),
                    num_groups: groups as i32,
                    pool_start_index: pool_start as i32,
                    max_position: self.bufs.max_positions as i32,
                    eps: self.dims.eps,
                },
                stream,
            )?;
            // VLM prompt: pooled keys must be roped at the 3D MRoPE position of token 4*g
            // (the pool kernel roped them at scalar `4*g`). `d_idx_pooled` rows for this chunk
            // are contiguous from `pool_start`; the fix kernel reads the persistent history
            // table (positions past it use the isotropic decode delta).
            if self.mrope_pool_active {
                if let Some(ref tab) = self.mrope_pool_table {
                    onecat_ops::vision::hy41_indexer_pool_mrope_fix_fp16(
                        DeviceMutPtr::from_buf_offset(&ib.d_idx_pooled, pooled_off),
                        DevicePtr::from_buf(&self.bufs.rope_cache_dsa),
                        DevicePtr::from_buf(tab),
                        self.mrope_pool_tab_len as i32,
                        self.mrope_pool_tab_len as i32,
                        self.step_meta.pool_delta,
                        self.bufs.max_positions as i32,
                        pool_start as i32,
                        groups as i32,
                        stream,
                    )?;
                }
            }
        }

        // 4. Keep the last `rem` rows of ext as the new incomplete-group tail.
        if rem > 0 {
            let src_off = groups * HY41_INDEX_KPOOL * ext_stride;
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: DevicePtr::from_buf_offset(&ib.d_idx_ik_ext, src_off).as_ptr(),
                    dst: DeviceMutPtr::from_buf_offset(&ib.d_idx_tail_ik, tail_base_off).as_mut_ptr(),
                    num_rows: rem as i32,
                    copy_cols: hd as i32,
                    src_stride: hd as i32,
                    src_col_off: 0,
                    dst_stride: hd as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Computes `iq`, `hw`, the 16-head additive scores against all completed pools, and runs
    /// causal top-511 pool selection into `d_idx_sel` / `d_idx_sel_count`. Returns `n_pools_new`.
    pub(super) fn indexer_select(
        &self,
        sess: &Session,
        il: usize,
        seq_idx: usize,
        q_start: usize,
        num_tokens: usize,
        d_normed: DevicePtr,
        stream: OnecatStream,
    ) -> Result<usize> {
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("IndexPool buffers missing on layer {il}"))?;
        let iw = self.weights.layers[il]
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("IndexPool weights missing on DSA layer {il}"))?;
        let iw = *iw;
        let slot = dsa_slot(il);
        let bank = self.indexer_bank_for_seq(seq_idx)?;
        let base = *self.indexer_banks.get(bank).ok_or_else(|| {
            anyhow::anyhow!("Hy4.1 IndexPool: bank {bank} out of range for layer {il}")
        })?;
        let groups = (base.tail_count + num_tokens) / HY41_INDEX_KPOOL;
        let n_pools = base.n_pools + groups;
        if n_pools == 0 || n_pools > ib.max_pools {
            bail!(
                "Hy4.1 IndexPool: invalid n_pools={n_pools} (max_pools={}) on layer {il}",
                ib.max_pools
            );
        }
        let t = num_tokens as i32;
        let n = n_pools as i32;
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();
        let d_normed_seq = d_normed.byte_add(q_start * HY41_HIDDEN * 2);
        let iq_row_bytes = HY41_INDEX_HEADS * HY41_INDEX_HEAD_DIM * 2;

        // 1. iq = rope_tail64(qr @ query_projection^T) -> [T, 16, 128].
        iw.query_proj.forward(
            sess,
            DevicePtr::from_buf_offset(&ib.d_idx_qr, q_start * HY41_INDEX_QR_DIM * 2),
            DeviceMutPtr::from_buf_offset(&ib.d_idx_iq, q_start * iq_row_bytes),
            t,
            ws,
            ws_bytes,
            stream,
        )?;
        let iq_inout = ib
            .d_idx_iq
            .as_mut_ptr()
            .cast::<u8>()
            .wrapping_add(q_start * iq_row_bytes)
            .cast();
        if self.step_meta.mrope_rope_stride > 0 {
            onecat_ops::vision::hy41_rope_tail64_mrope_fp16(
                DeviceMutPtr::from_raw(iq_inout),
                DevicePtr::from_buf(&self.bufs.rope_cache_dsa),
                DevicePtr::from_buf(&self.bufs.d_mrope_rope_positions),
                self.step_meta.mrope_rope_stride as i32,
                t,
                HY41_INDEX_HEADS as i32,
                HY41_INDEX_HEAD_DIM as i32,
                self.bufs.max_positions as i32,
                stream,
            )?;
        } else {
            rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: iq_inout,
                    cos_sin_cache: self.bufs.rope_cache_dsa.as_ptr().cast::<f32>(),
                    positions: DevicePtr::from_buf(&self.bufs.step_io.d_positions)
                        .byte_add(q_start * 4)
                        .as_typed_ptr(),
                    num_tokens: t,
                    num_heads: HY41_INDEX_HEADS as i32,
                    head_dim: HY41_INDEX_HEAD_DIM as i32,
                    max_position: self.bufs.max_positions as i32,
                    pos_offset: 0,
                    inverse: false,
                },
                stream,
            )?;
        }

        // 2. hw = cur @ head_weight_projection^T (raw F32; scale applied in score_accum).
        iw.head_weight_proj.forward_fp32(
            sess,
            d_normed_seq,
            DeviceMutPtr::from_buf_offset(&ib.d_idx_hw, q_start * HY41_INDEX_HEADS * 4),
            t,
            ws,
            ws_bytes,
            stream,
        )?;

        // 3. scores = sum_h relu(iq_h . pooled_p) * hw[t,h] / sqrt(128*16), accumulating 16 heads.
        // Query rows are processed in tiles of `tile_rows = max(t_cap / 16, 1)` rows. Each
        // tile runs the fused H=16 FP16 HMMA884 score kernel (query x pooled -> weighted
        // ReLU head sum directly into the tile score buffer; no per-head FP32 temporary) and
        // the causal top-pool selection for those rows.
        let pooled_layer_off = ib.pooled_layer_offset_bytes(bank, slot);
        let pooled_base = DevicePtr::from_buf_offset(&ib.d_idx_pooled, pooled_layer_off);
        let iq_stride = HY41_INDEX_HEADS * HY41_INDEX_HEAD_DIM; // 2048 elements per token
        let tile_rows = indexer_tile_rows(self.bufs.t_cap);
        let total_rows = t as usize;
        let mut row0 = 0usize;
        while row0 < total_rows {
            let trows = (total_rows - row0).min(tile_rows);
            let global_row = q_start + row0;
            let a_off = global_row * iq_stride * 2;
            let hw_off = global_row * HY41_INDEX_HEADS * 4;
            indexer_score_hmma_fp16(
                &OnecatHy41IndexerScoreHmmaDesc {
                    q: DevicePtr::from_buf_offset(&ib.d_idx_iq, a_off).as_ptr(),
                    keys: pooled_base.as_ptr(),
                    hw: DevicePtr::from_buf_offset(&ib.d_idx_hw, hw_off)
                        .as_ptr()
                        .cast::<f32>(),
                    scores: ib.d_idx_scores.as_mut_ptr().cast::<f32>(),
                    num_queries: trows as i32,
                    n_pools: n,
                    hw_scale: HY41_INDEX_HW_SCALE,
                },
                stream,
            )?;
            indexer_select_fp16(
                &OnecatHy41IndexerSelectDesc {
                    scores: ib.d_idx_scores.as_ptr().cast::<f32>(),
                    // Logical token indices (not RoPE positions): causal `pos/4` group count.
                    positions: DevicePtr::from_buf_offset(
                        &self.bufs.d_logical_positions,
                        global_row * 4,
                    )
                        .as_typed_ptr(),
                    sel_idx: DeviceMutPtr::from_buf_offset(
                        &ib.d_idx_sel,
                        global_row * HY41_INDEX_MAX_SEL * 4,
                    )
                    .as_mut_ptr()
                    .cast::<i32>(),
                    sel_count: DeviceMutPtr::from_buf_offset(&ib.d_idx_sel_count, global_row * 4)
                        .as_mut_ptr()
                        .cast::<i32>(),
                    num_queries: trows as i32,
                    n_pools: n,
                    max_sel: HY41_INDEX_MAX_SEL as i32,
                    n_top_pool: HY41_INDEX_N_TOP_POOL as i32,
                    kpool: HY41_INDEX_KPOOL as i32,
                },
                stream,
            )?;
            row0 += trows;
        }
        Ok(n_pools)
    }

    /// Decode (`q_len == 1`, `seq_len > 2048`): gathers the selected compact latent KV rows
    /// into `d_kv_gather` with a **fixed** `HY41_INDEX_MAX_SEL` count. Unused rows are `-1`
    /// padded by the select kernel and zero-filled by the gather kernel; attention then uses
    /// `d_idx_iota` + device-side `sel_count` under `mask_mode=2`, so no `sel_count` host sync
    /// is needed per DSA layer.
    pub(super) fn indexer_decode_sparse_gather(
        &self,
        _sess: &Session,
        il: usize,
        seq_idx: usize,
        q_start: usize,
        stream: OnecatStream,
    ) -> Result<i32> {
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("IndexPool buffers missing on layer {il}"))?;
        let count = HY41_INDEX_MAX_SEL as i32;
        let bt = DevicePtr::from_buf(&self.bufs.d_block_table_padded)
            .byte_add(seq_idx * self.bufs.max_blocks_per_seq * 4);
        let sel = DevicePtr::from_buf_offset(&ib.d_idx_sel, q_start * HY41_INDEX_MAX_SEL * 4);
        self.kv_gather_sparse_latent(
            il,
            bt,
            sel,
            DeviceMutPtr::from_buf(&self.bufs.d_kv_gather),
            count,
            stream,
        )?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hy41_flash::types::HY41_INDEX_QR_DIM;

    #[test]
    fn dsa_slot_maps_all_dsa_layers_in_order() {
        for (slot, &layer) in HY41_DSA_LAYERS.iter().enumerate() {
            assert_eq!(dsa_slot(layer), slot);
        }
        assert_eq!(dsa_slot(0), 0);
        assert_eq!(dsa_slot(41), 11);
        // 2048 selected positions fit the 2048-column sel_idx rows.
        assert_eq!(HY41_INDEX_MAX_SEL, 2048);
        assert_eq!(HY41_INDEX_N_TOP_POOL * HY41_INDEX_KPOOL + HY41_INDEX_KPOOL, 2048);
        assert_eq!(HY41_INDEX_QR_DIM, 1024);
        assert_eq!(HY41_INDEX_HEADS, 16);
        assert_eq!(HY41_INDEX_HEAD_DIM, 128);
    }
}
