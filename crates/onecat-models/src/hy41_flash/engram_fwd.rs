// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash Engram injection (host row gather + GPU prepare/projections/gate).
//
// Exact 3-gram hashing needs the two tokens preceding each position. Prefill chunks and decode
// steps are handled per sequence: the runner keeps a rolling `[t-3, t-2, t-1]` history per
// scheduler state slot (`StepInput.state_slots`) and seeds chunked/prefix-cached prompts from
// `StepInput.engram_prefix_seeds`. For each sequence the virtual token list
// `[t-2, t-1, chunk...]` is hashed once and the first two rows are dropped; raw rows are read
// from the 66 GB int8 sidecar in parallel across host threads and streamed to the GPU in
// `ENGRAM_CHUNK`-token chunks.
//
// All four Engram layers of a forward share the same forward-start history (the hash depends
// only on the token stream, never on the layer); the rolling history is committed once after
// the layer loop by `commit_engram_history`. The synchronous host gather on the main thread
// overlaps the asynchronous GPU queue of the preceding layer, so no background prefetch worker
// is used (a worker regressed prefill by competing with kernel launches).

use anyhow::Result;
use onecat_ops::ihc_engram::{engram_inject_fp16, engram_prepare_rows_fp16};
use onecat_ops::tensor::tensor_slice_copy_fp16;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatEngramInjectDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use super::Hy41FlashRank;
use super::buffers::ENGRAM_CHUNK;
use super::engram::{advance_engram_history, initial_engram_history};
use super::types::{
    HY41_ENGRAM_EPS, HY41_ENGRAM_HEADS, HY41_ENGRAM_ROW_BYTES, HY41_HC_MULT, HY41_HIDDEN,
};

impl Hy41FlashRank {
    /// Applies the Engram 4-stream delta to `d_x` before attention on Engram layers.
    pub(super) fn engram_sublayer(
        &mut self,
        sess: &Session,
        il: usize,
        num_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(mod_idx) = self.dims.engram_module(il) else {
            return Ok(());
        };
        let ew = self
            .weights
            .layers[il]
            .engram
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Hy4.1 Engram weights missing for layer {il}"))?
            .clone();
        let meta = self.step_meta.clone();
        if meta.token_ids.len() < num_tokens || meta.query_start_loc.len() < meta.num_seqs + 1 {
            anyhow::bail!("Hy4.1 Engram: incomplete step metadata");
        }
        let h = HY41_HIDDEN as i32;
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();

        for s in 0..meta.num_seqs {
            let q_start = meta.query_start_loc[s] as usize;
            let q_end = meta.query_start_loc[s + 1] as usize;
            if q_end <= q_start {
                continue;
            }
            if q_end > meta.token_ids.len() || q_end > meta.positions.len() {
                anyhow::bail!(
                    "Hy4.1 Engram: query_start_loc[{s}+1]={q_end} exceeds step token range (tokens={}, positions={})",
                    meta.token_ids.len(),
                    meta.positions.len()
                );
            }
            let seq_tokens = q_end - q_start;
            let slot = meta.state_slots.get(s).copied().unwrap_or(-1);
            let slot_ok = slot >= 0 && (slot as usize) < self.engram_hist.len();
            let start_pos = meta
                .logical_positions
                .get(q_start)
                .copied()
                .or_else(|| meta.positions.get(q_start).copied())
                .unwrap_or(0);
            let stored = if slot_ok {
                self.engram_hist[slot as usize]
            } else {
                [-1i32; 3]
            };
            // Every Engram layer of this forward uses the same forward-start history.
            let hist3 = initial_engram_history(
                start_pos,
                stored,
                meta.engram_prefix_seeds.get(s).copied(),
            );

            // Virtual token list `[t-2, t-1, sequence...]`: hashing the whole list and dropping
            // the first two rows gives the exact reference 3-gram for every token.
            let mut vt = Vec::with_capacity(2 + seq_tokens);
            vt.push(hist3[1]);
            vt.push(hist3[2]);
            vt.extend_from_slice(&meta.token_ids[q_start..q_end]);

            let host = self.engram_host.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 Engram host reader missing for layer {il}")
            })?;
            let (all_rows, all_valid) = host.meta.hash_rows(mod_idx, &vt);
            let skip_rows = 2 * HY41_ENGRAM_HEADS;
            let (raw_all, valid_all) = host.gather_rows(
                mod_idx,
                &all_rows[skip_rows..],
                all_valid[skip_rows..].to_vec(),
            )?;

            let mut pos = q_start;
            while pos < q_end {
                let ct = (q_end - pos).min(ENGRAM_CHUNK);
                let tok_off = pos - q_start;
                let raw_start = tok_off * HY41_ENGRAM_HEADS * HY41_ENGRAM_ROW_BYTES;
                let raw_end = raw_start + ct * HY41_ENGRAM_HEADS * HY41_ENGRAM_ROW_BYTES;
                let mut valid_i32 = Vec::with_capacity(ct);
                let mut valid_f32 = Vec::with_capacity(ct);
                for t in 0..ct {
                    let ok = if valid_all[(tok_off + t) * HY41_ENGRAM_HEADS] > 0.0 {
                        1i32
                    } else {
                        0i32
                    };
                    valid_i32.push(ok);
                    valid_f32.push(ok as f32);
                }
                self.bufs
                    .d_eng_raw
                    .copy_from_host_slice(&raw_all[raw_start..raw_end], stream)?;
                self.bufs.d_eng_valid_i32.copy_from_host_slice(&valid_i32, stream)?;
                self.bufs.d_eng_valid_f32.copy_from_host_slice(&valid_f32, stream)?;

                engram_prepare_rows_fp16(
                    DevicePtr::from_buf(&self.bufs.d_eng_raw),
                    ew.head_norms,
                    DevicePtr::from_buf(&self.bufs.d_eng_valid_i32),
                    DeviceMutPtr::from_buf(&self.bufs.d_eng_r),
                    ct as i32,
                    stream,
                )?;

                // 5 projections [ct,1536] -> [ct,3072], packed row-major as kv [ct,5,3072].
                let write_proj = |proj: &super::types::Hy41Linear, col: usize| -> Result<()> {
                    proj.forward(
                        sess,
                        DevicePtr::from_buf(&self.bufs.d_eng_r),
                        DeviceMutPtr::from_buf(&self.bufs.d_eng_proj),
                        ct as i32,
                        ws,
                        ws_bytes,
                        stream,
                    )?;
                    tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: self.bufs.d_eng_proj.as_ptr(),
                            dst: self.bufs.d_eng_kv.as_mut_ptr(),
                            num_rows: ct as i32,
                            copy_cols: h,
                            src_stride: h,
                            src_col_off: 0,
                            dst_stride: (HY41_HC_MULT + 1) as i32 * h,
                            dst_col_off: col as i32 * h,
                        },
                        stream,
                    )?;
                    Ok(())
                };
                for (c, proj) in ew.key_projs.iter().enumerate() {
                    write_proj(proj, c)?;
                }
                write_proj(&ew.value_proj, HY41_HC_MULT)?;

                let x_off = pos * HY41_HC_MULT * HY41_HIDDEN * 2;
                engram_inject_fp16(
                    &OnecatEngramInjectDesc {
                        x_inout: self
                            .bufs
                            .d_x
                            .as_mut_ptr()
                            .cast::<u8>()
                            .wrapping_add(x_off)
                            .cast(),
                        kv: self.bufs.d_eng_kv.as_ptr(),
                        norm_key: ew.norm_key.as_ptr(),
                        norm_query: ew.norm_query.as_ptr(),
                        pre_gamma: ew.pre_gamma.as_ptr(),
                        per_hc_scales: ew.per_hc_scales.as_ptr(),
                        token_valid: DevicePtr::from_buf(&self.bufs.d_eng_valid_f32)
                            .as_typed_ptr::<f32>(),
                        num_tokens: ct as i32,
                        hc_mult: HY41_HC_MULT as i32,
                        hidden_size: h,
                        norm_eps: HY41_ENGRAM_EPS,
                    },
                    stream,
                )?;
                pos += ct;
            }
        }
        Ok(())
    }

    /// Commits the per-sequence rolling Engram 3-gram history once per successful forward.
    ///
    /// Every Engram layer of the forward hashed with the pre-forward history; advancing the
    /// stored history after the layer loop keeps chunked prefill and decode continuations on the
    /// exact reference token stream (and avoids corrupting the slot on an early forward error).
    pub(super) fn commit_engram_history(&mut self) -> Result<()> {
        let meta = &self.step_meta;
        if meta.num_seqs == 0 {
            return Ok(());
        }
        if meta.token_ids.len() < meta.num_tokens || meta.query_start_loc.len() < meta.num_seqs + 1 {
            anyhow::bail!("Hy4.1 Engram: incomplete step metadata");
        }
        for s in 0..meta.num_seqs {
            let q_start = meta.query_start_loc[s] as usize;
            let q_end = meta.query_start_loc[s + 1] as usize;
            if q_end <= q_start {
                continue;
            }
            if q_end > meta.token_ids.len() || q_end > meta.positions.len() {
                anyhow::bail!(
                    "Hy4.1 Engram: query_start_loc[{s}+1]={q_end} exceeds step token range (tokens={}, positions={})",
                    meta.token_ids.len(),
                    meta.positions.len()
                );
            }
            let slot = meta.state_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 || slot as usize >= self.engram_hist.len() {
                continue;
            }
            let slot = slot as usize;
            let start_pos = meta
                .logical_positions
                .get(q_start)
                .copied()
                .or_else(|| meta.positions.get(q_start).copied())
                .unwrap_or(0);
            let hist_start = initial_engram_history(
                start_pos,
                self.engram_hist[slot],
                meta.engram_prefix_seeds.get(s).copied(),
            );
            self.engram_hist[slot] =
                advance_engram_history(hist_start, &meta.token_ids[q_start..q_end]);
        }
        Ok(())
    }
}
