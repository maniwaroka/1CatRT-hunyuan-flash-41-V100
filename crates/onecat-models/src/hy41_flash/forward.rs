// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash M1 eager text-only forward pass (42 layers, TP4).

use std::sync::atomic::{AtomicU8, Ordering};

use anyhow::{Result, bail};
use onecat_ops::ihc_engram::ihc_head_fp16;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc::rms_norm_fp16;
use onecat_ops::tensor::{embedding_lookup_fp16, tensor_slice_copy_fp16};
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatDtype, OnecatIhcHeadDesc,
    OnecatRmsNormDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use super::Hy41FlashRank;
use super::types::{HY41_HC_MULT, HY41_HIDDEN, HY41_LAYERS, HY41_VOCAB};

/// Process-wide capability cache for the fused prefill all-reduce + RMSNorm kernel:
/// 0 = unknown (probe on first eligible call), 1 = supported, 2 = unsupported (use fallback).
static FUSED_AR_SUPPORT: AtomicU8 = AtomicU8::new(0);
const FUSED_AR_UNKNOWN: u8 = 0;
const FUSED_AR_ON: u8 = 1;
const FUSED_AR_OFF: u8 = 2;

impl Hy41FlashRank {
    #[inline]
    pub(super) fn rms_norm(
        &self,
        input: DevicePtr,
        weight: DevicePtr,
        output: DeviceMutPtr,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: input.as_ptr(),
                weight: weight.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps: self.dims.eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )
    }

    pub(super) fn all_reduce_fp16(
        &self,
        comm: Option<&onecat_ops::Comm>,
        src: DevicePtr,
        dst: DeviceMutPtr,
        numel: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.tp_size <= 1 {
            return ops_mem::memcpy_d2d_async(
                dst,
                src,
                numel * 2,
                stream,
            );
        }
        let comm = comm.ok_or_else(|| {
            anyhow::anyhow!("Hy4.1 TP{} requires a TP communicator for all-reduce", self.tp_size)
        })?;
        onecat_ops::comm::all_reduce(comm, src, dst, numel, OnecatDtype::ONECAT_DTYPE_FP16, stream)
    }

    /// TP all-reduce of a row-parallel partial held in `d_sub_out`, followed by RMSNorm with
    /// the result written back in place to `d_sub_out`.
    ///
    /// For eligible prefill steps this tries the SM70 sequence-parallel fused kernel
    /// (`prefill_push_rs_rms_norm_ag_fp16` with `residual_inout = null`: Reduce-Scatter + pure
    /// RMSNorm + AllGather in one launch, using fewer PCIe bytes than the host-copy all-reduce).
    /// Support is probed once per process; any unsupported/alignment result, single-rank TP,
    /// small M or non-divisible M falls back to the exact existing two-step path
    /// (`all_reduce_fp16` into `d_ar_out` then `rms_norm` back into `d_sub_out`).
    pub(super) fn all_reduce_rms_norm_sub_out(
        &self,
        comm: Option<&onecat_ops::Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.tp_size > 1
            && num_tokens >= 128
            && (self.tp_size == 2 || self.tp_size == 4)
            && (num_tokens as usize).is_multiple_of(self.tp_size)
            && hidden_size > 0
            && (hidden_size as usize).is_multiple_of(8)
            && hidden_size <= 8192
            && FUSED_AR_SUPPORT.load(Ordering::Relaxed) != FUSED_AR_OFF
        {
            if let Some(comm_ref) = comm {
                let desc = OnecatCommRmsNormDesc {
                    hidden_inout: self.bufs.d_sub_out.as_mut_ptr(),
                    residual_inout: std::ptr::null_mut(),
                    norm_weight: norm_weight.as_ptr(),
                    k16_output: std::ptr::null_mut(),
                    num_tokens,
                    hidden_size,
                    eps: self.dims.eps,
                    gemma_style: false,
                    recv_only: false,
                };
                match onecat_ops::comm::prefill_push_rs_rms_norm_ag_fp16(comm_ref, &desc, stream) {
                    Ok(()) => {
                        if FUSED_AR_SUPPORT.swap(FUSED_AR_ON, Ordering::Relaxed)
                            == FUSED_AR_UNKNOWN
                        {
                            tracing::info!(
                                tp = self.tp_size,
                                num_tokens,
                                hidden_size,
                                "Hy4.1 prefill all-reduce+RMSNorm: fused push RS+norm+AG active"
                            );
                        }
                        return Ok(());
                    }
                    Err(e) => {
                        if FUSED_AR_SUPPORT.swap(FUSED_AR_OFF, Ordering::Relaxed)
                            == FUSED_AR_UNKNOWN
                        {
                            tracing::warn!(
                                tp = self.tp_size,
                                num_tokens,
                                hidden_size,
                                error = %e,
                                "Hy4.1 prefill fused RS+norm+AG unsupported; using all-reduce + RMSNorm fallback"
                            );
                        }
                    }
                }
            }
        }
        self.all_reduce_fp16(
            comm,
            DevicePtr::from_buf(&self.bufs.d_sub_out),
            DeviceMutPtr::from_buf(&self.bufs.d_ar_out),
            (num_tokens as usize) * (hidden_size as usize),
            stream,
        )?;
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_ar_out),
            norm_weight,
            DeviceMutPtr::from_buf(&self.bufs.d_sub_out),
            num_tokens,
            hidden_size,
            stream,
        )
    }

    /// Runs the full text-only forward pass and writes the selected logit rows into `d_logits`.
    pub(super) fn forward_impl(
        &mut self,
        sess: &Session,
        comm: Option<&onecat_ops::Comm>,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<()> {
        let meta = self.step_meta.clone();
        let num_tokens = meta.num_tokens;
        let num_seqs = meta.num_seqs;
        if num_tokens == 0 || num_seqs == 0 {
            return Ok(());
        }
        if num_tokens > self.bufs.t_cap {
            bail!("Hy4.1: num_tokens {num_tokens} > capacity {}", self.bufs.t_cap);
        }
        if num_seqs > self.bufs.b_cap {
            bail!("Hy4.1: num_seqs {num_seqs} > capacity {}", self.bufs.b_cap);
        }
        let t = num_tokens as i32;
        let hidden = HY41_HIDDEN as i32;
        // DFly capture rows for this forward (verify rows or prefill logit rows).
        if self.dfly.is_some() {
            self.dfly_begin_forward(logit_token_indices, num_tokens, &meta.mtp_seq_slots)?;
        }
        if num_seqs > 1
            && (meta.mrope_rope_stride > 0 || !meta.vision_inputs.is_empty())
        {
            bail!(
                "Hy4.1 multimodal/MRoPE steps currently require a single sequence \
                 (num_seqs={num_seqs}, mrope_stride={}, vision_inputs={})",
                meta.mrope_rope_stride,
                meta.vision_inputs.len()
            );
        }
        // Multimodal requests are serialized by the scheduler, so a multi-sequence step is
        // always text-only: drop any sticky VLM pooled-key MRoPE state left by an earlier turn.
        if num_seqs > 1 && self.mrope_pool_active {
            self.mrope_hist.clear();
            self.mrope_pool_active = false;
            self.mrope_pool_tab_len = 0;
        }
        // 0a. M1.5 IndexPool plan per sequence (only when `plan.max_context > 2048`). Each
        // sequence has its own persistent bank; fresh prompts at position 0 reset that bank.
        let mut indexer_plans = Vec::new();
        if self.indexer_enabled() {
            if meta.query_start_loc.len() != num_seqs + 1
                || meta.query_start_loc[0] != 0
                || meta.query_start_loc[num_seqs] != t
                || meta.logical_positions.len() != num_tokens
            {
                bail!(
                    "Hy4.1 M1.5 IndexPool invalid step layout (query_start_loc={:?}, num_seqs={num_seqs}, num_tokens={t})",
                    meta.query_start_loc
                );
            }
            let mut used_banks = vec![false; self.indexer_banks.len()];
            for s in 0..num_seqs {
                let q0 = meta.query_start_loc[s] as usize;
                let q1 = meta.query_start_loc[s + 1] as usize;
                let slot = meta.state_slots.get(s).copied().unwrap_or(-1);
                let bank = self.indexer_bank_for_slot(slot).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Hy4.1 M1.5 IndexPool: sequence {s} active slot {slot} has no bound bank"
                    )
                })?;
                if used_banks[bank] {
                    bail!(
                        "Hy4.1 M1.5 IndexPool: two sequences in one step share bank {bank} (slots={:?})",
                        meta.state_slots
                    );
                }
                used_banks[bank] = true;
                let plan = super::types::plan_indexer_segment(
                    &meta.logical_positions[q0..q1],
                    &self.indexer_banks[bank],
                )
                .map_err(|e| {
                    anyhow::anyhow!(
                        "{e} [seq={s} slot={slot} bank={bank} bank_state={:?} all_banks={:?} slot_banks={:?} bank_owners={:?}]",
                        self.indexer_banks[bank],
                        self.indexer_banks,
                        self.indexer_slot_banks,
                        self.indexer_bank_owners
                    )
                })?;
                self.indexer_banks[bank] = plan.base;
                indexer_plans.push((bank, plan));
            }
        }
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();

        // 0. Pad block table rows to our fixed stride for the KV gather kernel.
        let bt_stride = self.bufs.max_blocks_per_seq;
        let mut padded_bt = vec![-1i32; num_seqs * bt_stride];
        let src_stride = meta.max_blocks_per_seq.max(1);
        for s in 0..num_seqs {
            let src_off = s * src_stride;
            let copy = src_stride.min(bt_stride).min(meta.block_table.len().saturating_sub(src_off));
            if copy > 0 {
                padded_bt[s * bt_stride..s * bt_stride + copy]
                    .copy_from_slice(&meta.block_table[src_off..src_off + copy]);
            }
        }
        if !padded_bt.is_empty() {
            self.bufs
                .d_block_table_padded
                .copy_from_host_slice(&padded_bt, stream)?;
        }

        // 1. Token embedding -> scatter projected image rows at image-pad positions ->
        //    replicate to all 4 iHC streams.
        embedding_lookup_fp16(
            DevicePtr::from_buf(&self.bufs.step_io.d_token_ids),
            self.weights.embed_tokens,
            DeviceMutPtr::from_buf(&self.bufs.d_embed),
            t,
            hidden,
            HY41_VOCAB as i32,
            stream,
        )?;
        if !meta.vision_inputs.is_empty() {
            let Some(vw) = self.weights.vision.as_ref() else {
                bail!(
                    "Hy4.1 vision: received {} image input(s), but the loaded pack has no vit.* \
                     vision weights (repack with include_vision)",
                    meta.vision_inputs.len()
                );
            };
            let Some(vs) = self.vision.as_mut() else {
                bail!("Hy4.1 vision: vision encoder state is not initialized");
            };
            let d_embed = DeviceMutPtr::from_buf(&self.bufs.d_embed);
            vs.encode_and_scatter(sess, vw, d_embed, t, &meta.vision_inputs, stream)?;
        }
        for s in 0..HY41_HC_MULT {
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.bufs.d_embed.as_ptr(),
                    dst: self.bufs.d_x.as_mut_ptr(),
                    num_rows: t,
                    copy_cols: hidden,
                    src_stride: hidden,
                    src_col_off: 0,
                    dst_stride: HY41_HC_MULT as i32 * hidden,
                    dst_col_off: s as i32 * hidden,
                },
                stream,
            )?;
        }

        // 2. Decoder layers.
        for il in 0..HY41_LAYERS {
            if self.dims.is_engram(il) {
                self.engram_sublayer(sess, il, num_tokens, stream)?;
            }
            self.ihc_pre(sess, il, true, t, stream)?;
            self.attention_sublayer(sess, comm, il, t, stream)?;
            self.ihc_post(sess, t, stream)?;
            self.ihc_pre(sess, il, false, t, stream)?;
            self.mlp_sublayer(sess, comm, il, t, stream)?;
            self.ihc_post(sess, t, stream)?;
        }
        // Commit the per-sequence Engram 3-gram history once after all Engram layers ran.
        self.commit_engram_history()?;

        // 3. Final hc_head -> rms_norm(model.norm.weight)
        let w = &self.weights;
        ihc_head_fp16(
            &OnecatIhcHeadDesc {
                x: self.bufs.d_x.as_ptr(),
                hc_fn: w.hc_head_fn.as_typed_ptr::<f32>(),
                hc_base: w.hc_head_base.as_typed_ptr::<f32>(),
                hc_scale: w.hc_head_scale.as_typed_ptr::<f32>(),
                out: self.bufs.d_ar_out.as_mut_ptr(),
                num_tokens: t,
                hc_mult: HY41_HC_MULT as i32,
                hidden_size: hidden,
                norm_eps: self.dims.eps,
                hc_eps: self.dims.hc_eps,
            },
            stream,
        )?;
        rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.bufs.d_ar_out.as_ptr(),
                weight: w.final_norm.as_ptr(),
                output: self.bufs.d_hidden.as_mut_ptr(),
                num_tokens: t,
                hidden_size: hidden,
                eps: self.dims.eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        self.dfly_capture_hidden(stream)?;

        // 4. Select logit rows and project through the replicated LM head.
        let rows: usize;
        let lm_input: DevicePtr;
        match logit_token_indices {
            Some(idx) if idx.is_empty() => {
                self.dfly_after_forward(stream)?;
                return Ok(());
            }
            Some(idx) => {
                if idx.len() > self.bufs.logit_rows_cap {
                    bail!(
                        "Hy4.1: logit rows {} > capacity {}",
                        idx.len(),
                        self.bufs.logit_rows_cap
                    );
                }
                for (r, &tok) in idx.iter().enumerate() {
                    if tok < 0 || tok >= t {
                        bail!("Hy4.1: logit_token_indices[{r}]={tok} out of 0..{t}");
                    }
                }
                rows = idx.len();
                let identity = rows == num_tokens
                    && idx.iter().enumerate().all(|(i, &v)| v as usize == i);
                if identity {
                    lm_input = DevicePtr::from_buf(&self.bufs.d_hidden);
                } else {
                    let row_bytes = HY41_HIDDEN * 2;
                    for (r, &tok) in idx.iter().enumerate() {
                        let dst = DeviceMutPtr::from_buf_offset(&self.bufs.d_lm_in, r * row_bytes);
                        let src =
                            DevicePtr::from_buf_offset(&self.bufs.d_hidden, tok as usize * row_bytes);
                        ops_mem::memcpy_d2d_async(dst, src, row_bytes, stream)?;
                    }
                    lm_input = DevicePtr::from_buf(&self.bufs.d_lm_in);
                }
            }
            None => {
                if num_tokens != num_seqs {
                    bail!(
                        "Hy4.1: logit_token_indices required when num_tokens ({num_tokens}) != num_seqs ({num_seqs})"
                    );
                }
                rows = num_tokens;
                if rows > self.bufs.logit_rows_cap {
                    bail!(
                        "Hy4.1: logit rows {rows} > capacity {}",
                        self.bufs.logit_rows_cap
                    );
                }
                lm_input = DevicePtr::from_buf(&self.bufs.d_hidden);
            }
        }
        if rows > 0 {
            self.weights.lm_head.forward(
                sess,
                lm_input,
                DeviceMutPtr::from_buf(&self.bufs.d_logits),
                rows as i32,
                ws,
                ws_bytes,
                stream,
            )?;
        }
        // Commit the IndexPool state only after the whole forward (including LM head) succeeded.
        for (bank, plan) in indexer_plans {
            self.indexer_banks[bank] = plan.new_state;
        }
        self.dfly_after_forward(stream)?;
        Ok(())
    }

    /// iHC pre: `cur = sum_h x_h * pre_h` (FP16) and `post [T,4]` (F32).
    pub(super) fn ihc_pre(
        &self,
        sess: &Session,
        il: usize,
        is_attn: bool,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let lw = &self.weights.layers[il];
        let (hc_fn, hc_base, hc_scale) = if is_attn {
            (lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale)
        } else {
            (lw.hc_mlp_fn, lw.hc_mlp_base, lw.hc_mlp_scale)
        };
        let _ = sess;
        onecat_ops::ihc_engram::ihc_pre_fp16(
            &onecat_ops::OnecatIhcPreDesc {
                x: self.bufs.d_x.as_ptr(),
                hc_fn: hc_fn.as_typed_ptr::<f32>(),
                hc_base: hc_base.as_typed_ptr::<f32>(),
                hc_scale: hc_scale.as_typed_ptr::<f32>(),
                cur: self.bufs.d_cur.as_mut_ptr(),
                post: self.bufs.d_post.as_mut_ptr().cast::<f32>(),
                num_tokens,
                hc_mult: HY41_HC_MULT as i32,
                hidden_size: HY41_HIDDEN as i32,
                norm_eps: self.dims.eps,
                hc_eps: self.dims.hc_eps,
                hc_magnitude: self.dims.hc_magnitude,
            },
            stream,
        )
    }

    /// iHC post: `x_h += y * post_h` in place on the 4-stream residual.
    pub(super) fn ihc_post(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = sess;
        onecat_ops::ihc_engram::ihc_post_fp16(
            &onecat_ops::OnecatIhcPostDesc {
                x: self.bufs.d_x.as_ptr(),
                y: self.bufs.d_sub_out.as_ptr(),
                post: self.bufs.d_post.as_ptr().cast::<f32>(),
                x_out: self.bufs.d_x.as_mut_ptr(),
                num_tokens,
                hc_mult: HY41_HC_MULT as i32,
                hidden_size: HY41_HIDDEN as i32,
            },
            stream,
        )
    }
}
