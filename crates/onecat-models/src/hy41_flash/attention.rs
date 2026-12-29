// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash attention sublayer (MLA DSA/SWA, sink softmax, output gate, iHC,
// M1.5 compressed IndexPool sparse DSA beyond 2048 tokens).

use anyhow::{Result, bail};
use onecat_ops::mla::{
    attn_seg_accumulate_fp32, attn_seg_finalize_fp16, mla_sink_attn_fp16,
    mla_sink_attn_prefill_fp16, mla_sink_attn_prefill_seg_fp16, rope_apply_tail64_fp16,
};
use onecat_ops::tensor::tensor_slice_copy_fp16;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatHy41AttnSegAccumDesc, OnecatHy41AttnSegFinalizeDesc,
    OnecatHy41MlaPrefillSegDesc, OnecatMlaSinkAttnDesc, OnecatMlaSinkAttnPrefillDesc,
    OnecatRopeTailDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use super::Hy41FlashRank;
use super::types::{
    HY41_DSA_CAUSAL_LIMIT, HY41_HIDDEN, HY41_INDEX_MAX_SEL, HY41_KV_EXPAND, HY41_KV_LATENT,
    HY41_KV_LORA, HY41_QK_HEAD, HY41_QK_NOPE, HY41_QK_ROPE, HY41_Q_LORA, HY41_SWA_WINDOW,
    HY41_V_HEAD,
};

/// Per-sequence attention launch parameters (selected by the DSA/SWA/IndexPool path).
struct AttnPlan {
    /// Absolute position of key buffer slot 0 (`k_pos_offset` for the kernel).
    k_pos_offset: i32,
    /// Number of keys in `d_kv_gather` / expanded kv_b.
    key_count: i32,
    window: i32,
    mask_mode: i32,
    sel_idx: *const i32,
    sel_count: *const i32,
    sel_stride: i32,
    q_positions: *const i32,
    /// `d_kv_gather` was already filled (decode compact sparse gather).
    gathered: bool,
}

impl Hy41FlashRank {
    /// Runs the attention sublayer for layer `il` (assumes `d_cur` holds the iHC-mixed `cur`
    /// and `d_post` the iHC post vector; updates `d_x` in place via `hc_post`).
    pub(super) fn attention_sublayer(
        &mut self,
        sess: &Session,
        comm: Option<&onecat_ops::Comm>,
        il: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (is_dsa, local_heads) = {
            let lw = &self.weights.layers[il];
            (lw.is_dsa, lw.local_heads)
        };
        let indexer = is_dsa && self.indexer_enabled();
        let hidden = HY41_HIDDEN as i32;

        // 1. input_layernorm(cur) -> d_hidden (reused as normed-cur scratch during layers)
        {
            let lw = &self.weights.layers[il];
            self.rms_norm(
                DevicePtr::from_buf(&self.bufs.d_cur),
                lw.input_layernorm,
                DeviceMutPtr::from_buf(&self.bufs.d_hidden),
                num_tokens,
                hidden,
                stream,
            )?;
        }
        let d_normed = DevicePtr::from_buf(&self.bufs.d_hidden);

        // 1b. M1.5 IndexPool: advance the persistent pool/tail state for this DSA layer on every
        // forward (even while seq_len <= 2048) so chunk 2 / decode beyond 2048 has full history.
        // Each sequence owns a separate bank; process its contiguous token segment.
        let meta = self.step_meta.clone();
        let num_seqs = meta.num_seqs;
        if indexer {
            for s in 0..num_seqs {
                let q_start = meta.query_start_loc[s] as usize;
                let q_len = (meta.query_start_loc[s + 1] - meta.query_start_loc[s]) as usize;
                if q_len > 0 {
                    self.indexer_pool_update(
                        sess,
                        il,
                        s,
                        q_start,
                        q_len,
                        d_normed,
                        stream,
                    )?;
                }
            }
        }

        // 2. q_a_proj -> rmsnorm(q_a_layernorm) -> q_b_proj -> RoPE(tail64).
        // With the IndexPool active the normalized `qr` is kept in `d_idx_qr` for the indexer.
        let (q_a, q_b, kv_cmpr_p, k_pe_p, kv_b, o_proj, linear_gate, sink, q_a_ln, kv_a_ln, post_norm) = {
            let a = &self.weights.layers[il].attn;
            (
                a.q_a_proj,
                a.q_b_proj,
                a.kv_cmpr_proj,
                a.k_pe_proj,
                a.kv_b_proj,
                a.o_proj,
                a.linear_gate,
                a.sink,
                a.q_a_layernorm,
                a.kv_a_layernorm,
                a.post_proj_norm,
            )
        };
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();
        q_a.forward(
            sess,
            d_normed,
            DeviceMutPtr::from_buf(&self.bufs.d_qr),
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )?;
        let qr_norm_out = if indexer {
            let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4.1 M1.5 IndexPool buffers missing on DSA layer {il}")
            })?;
            DeviceMutPtr::from_buf(&ib.d_idx_qr)
        } else {
            DeviceMutPtr::from_buf(&self.bufs.d_sub_out)
        };
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_qr),
            q_a_ln,
            qr_norm_out,
            num_tokens,
            HY41_Q_LORA as i32,
            stream,
        )?;
        q_b.forward(
            sess,
            qr_norm_out.as_const(),
            DeviceMutPtr::from_buf(&self.bufs.d_q),
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )?;
        let rope_cache = if is_dsa {
            &self.bufs.rope_cache_dsa
        } else {
            &self.bufs.rope_cache_swa
        };
        if self.step_meta.mrope_rope_stride > 0 {
            onecat_ops::vision::hy41_rope_tail64_mrope_fp16(
                DeviceMutPtr::from_buf(&self.bufs.d_q),
                DevicePtr::from_buf(rope_cache),
                DevicePtr::from_buf(&self.bufs.d_mrope_rope_positions),
                self.step_meta.mrope_rope_stride as i32,
                num_tokens,
                local_heads as i32,
                HY41_QK_HEAD as i32,
                self.bufs.max_positions as i32,
                stream,
            )?;
        } else {
            rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.bufs.d_q.as_mut_ptr(),
                    cos_sin_cache: rope_cache.as_ptr().cast::<f32>(),
                    positions: DevicePtr::from_buf(&self.bufs.step_io.d_positions).as_typed_ptr(),
                    num_tokens,
                    num_heads: local_heads as i32,
                    head_dim: HY41_QK_HEAD as i32,
                    max_position: self.bufs.max_positions as i32,
                    pos_offset: 0,
                    inverse: false,
                },
                stream,
            )?;
        }

        // 3. kv_a: kv_cmpr = rmsnorm(kv_a[:, :512]); k_pe = rope(kv_a[:, 512:])
        kv_cmpr_p.forward(
            sess,
            d_normed,
            DeviceMutPtr::from_buf(&self.bufs.d_kv_cmpr),
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )?;
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_kv_cmpr),
            kv_a_ln,
            DeviceMutPtr::from_buf(&self.bufs.d_sub_out),
            num_tokens,
            HY41_KV_LORA as i32,
            stream,
        )?;
        k_pe_p.forward(
            sess,
            d_normed,
            DeviceMutPtr::from_buf(&self.bufs.d_kpe),
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )?;
        if self.step_meta.mrope_rope_stride > 0 {
            onecat_ops::vision::hy41_rope_tail64_mrope_fp16(
                DeviceMutPtr::from_buf(&self.bufs.d_kpe),
                DevicePtr::from_buf(rope_cache),
                DevicePtr::from_buf(&self.bufs.d_mrope_rope_positions),
                self.step_meta.mrope_rope_stride as i32,
                num_tokens,
                1,
                HY41_QK_ROPE as i32,
                self.bufs.max_positions as i32,
                stream,
            )?;
        } else {
            rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.bufs.d_kpe.as_mut_ptr(),
                    cos_sin_cache: rope_cache.as_ptr().cast::<f32>(),
                    positions: DevicePtr::from_buf(&self.bufs.step_io.d_positions).as_typed_ptr(),
                    num_tokens,
                    num_heads: 1,
                    head_dim: HY41_QK_ROPE as i32,
                    max_position: self.bufs.max_positions as i32,
                    pos_offset: 0,
                    inverse: false,
                },
                stream,
            )?;
        }
        // Assemble [T, 576] latent rows for the scatter kernel: cmpr[0..512] + k_pe[512..576].
        tensor_slice_copy_fp16(
            &OnecatSliceCopyDesc {
                src: self.bufs.d_sub_out.as_ptr(),
                dst: self.bufs.d_kv_latent.as_mut_ptr(),
                num_rows: num_tokens,
                copy_cols: HY41_KV_LORA as i32,
                src_stride: HY41_KV_LORA as i32,
                src_col_off: 0,
                dst_stride: HY41_KV_LATENT as i32,
                dst_col_off: 0,
            },
            stream,
        )?;
        tensor_slice_copy_fp16(
            &OnecatSliceCopyDesc {
                src: self.bufs.d_kpe.as_ptr(),
                dst: self.bufs.d_kv_latent.as_mut_ptr(),
                num_rows: num_tokens,
                copy_cols: HY41_QK_ROPE as i32,
                src_stride: HY41_QK_ROPE as i32,
                src_col_off: 0,
                dst_stride: HY41_KV_LATENT as i32,
                dst_col_off: HY41_KV_LORA as i32,
            },
            stream,
        )?;
        self.kv_scatter_latent(
            il,
            DevicePtr::from_buf(&self.bufs.d_kv_latent),
            DevicePtr::from_buf(&self.bufs.step_io.d_slot_mapping),
            num_tokens,
            stream,
        )?;

        // 4. linear_gate (elementwise sigmoid applied inside the attention epilogue)
        linear_gate.forward(
            sess,
            d_normed,
            DeviceMutPtr::from_buf(&self.bufs.d_gate),
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )?;

        // 5. Per-sequence attention over the gathered history.
        let q_start_loc = &meta.query_start_loc;
        let seq_lens = &meta.seq_lens;
        let d_block_table = DevicePtr::from_buf(&self.bufs.d_block_table_padded);
        let q_head_stride = (local_heads * HY41_QK_HEAD) as usize;
        let gate_stride = q_head_stride;
        let mut dfly_selected_seq_mask = 0u32;
        for s in 0..num_seqs {
            let q_start = q_start_loc[s] as usize;
            let q_len = (q_start_loc[s + 1] - q_start_loc[s]) as i32;
            if q_len <= 0 {
                continue;
            }
            let seq_len = seq_lens[s];
            let bt_ptr = d_block_table.byte_add(s * self.bufs.max_blocks_per_seq * 4);
            let plan: AttnPlan;

            if indexer && (seq_len as usize) > HY41_DSA_CAUSAL_LIMIT {
                // ---- M1.5 compressed IndexPool sparse DSA path (seq_len > 2048) ----
                if s < 32 {
                    dfly_selected_seq_mask |= 1u32 << s;
                }
                self.indexer_select(
                    sess,
                    il,
                    s,
                    q_start,
                    q_len as usize,
                    d_normed,
                    stream,
                )?;
                let ib = self.bufs.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Hy4.1 M1.5 IndexPool buffers missing on DSA layer {il}")
                })?;
                if q_len > 1 {
                    // Long-context DFly verify (q_len <= 8): build the unique union of the
                    // per-query selections and use a compact key buffer. This replaces the
                    // O(seq_len) gather-all/expand-all prefill path while keeping the exact
                    // per-row sparse mask (mask_mode=2 over union indices).
                    let union = if (q_len as usize) <= super::dfly::DFLY_MAX_VERIFY
                        && seq_len >= super::dfly::dfly_verify_union_min_seq()
                        && self.dfly.is_some()
                    {
                        self.dfly_verify_union_prepare(
                            il,
                            q_len as usize,
                            q_start,
                            bt_ptr,
                            stream,
                        )?
                    } else {
                        None
                    };
                    if let Some((u, row_idx)) = union {
                        plan = AttnPlan {
                            k_pos_offset: 0,
                            key_count: u,
                            window: 0,
                            mask_mode: 2,
                            sel_idx: row_idx,
                            sel_count: ib
                                .d_idx_sel_count
                                .as_ptr()
                                .cast::<u8>()
                                .wrapping_add(q_start * 4)
                                .cast(),
                            sel_stride: HY41_INDEX_MAX_SEL as i32,
                            q_positions: std::ptr::null(),
                            gathered: true,
                        };
                    } else {
                        // Prefill / chunked prefill: gather all seq_len keys, mask via selected
                        // absolute token positions (`mask_mode=2` for the single sparse kernel).
                        plan = AttnPlan {
                            k_pos_offset: 0,
                            key_count: seq_len,
                            window: 0,
                            mask_mode: 2,
                            sel_idx: ib
                                .d_idx_sel
                                .as_ptr()
                                .cast::<u8>()
                                .wrapping_add(q_start * HY41_INDEX_MAX_SEL * 4)
                                .cast::<i32>(),
                            sel_count: ib
                                .d_idx_sel_count
                                .as_ptr()
                                .cast::<u8>()
                                .wrapping_add(q_start * 4)
                                .cast(),
                            sel_stride: HY41_INDEX_MAX_SEL as i32,
                            q_positions: std::ptr::null(),
                            gathered: false,
                        };
                    }
                } else {
                    // Decode: gather only the selected latent rows compactly, then run the
                    // causal mask over the compact key buffer (q_positions=NULL -> all keys).
                    let count =
                        self.indexer_decode_sparse_gather(sess, il, s, q_start, stream)?;
                    plan = AttnPlan {
                        k_pos_offset: 0,
                        key_count: count,
                        window: 0,
                        mask_mode: 2,
                        sel_idx: ib.d_idx_iota.as_ptr().cast::<i32>(),
                        sel_count: ib
                            .d_idx_sel_count
                            .as_ptr()
                            .cast::<u8>()
                            .wrapping_add(q_start * 4)
                            .cast(),
                        sel_stride: HY41_INDEX_MAX_SEL as i32,
                        q_positions: std::ptr::null(),
                        gathered: true,
                    };
                }
            } else if is_dsa {
                // M1 causal DSA path (seq_len <= 2048; also the only DSA path when max_ctx <= 2048).
                if (seq_len as usize) > HY41_DSA_CAUSAL_LIMIT {
                    bail!(
                        "Hy4.1 M1: DSA layer {il} sequence length {seq_len} > {HY41_DSA_CAUSAL_LIMIT} \
                         requires the compressed IndexPool; run with --max-context > 2048 to enable M1.5 \
                         (and --max-concurrency 1)"
                    );
                }
                plan = AttnPlan {
                    k_pos_offset: 0,
                    key_count: seq_len,
                    window: 0,
                    mask_mode: 0,
                    sel_idx: std::ptr::null(),
                    sel_count: std::ptr::null(),
                    sel_stride: 0,
                    // Logical positions come from kv_len/num_tokens/k_pos_offset inside the
                    // kernel (VLM decode `positions` carry the MRoPE delta).
                    q_positions: std::ptr::null(),
                    gathered: false,
                };
            } else {
                // SWA: causal window of 512 tokens over the gathered suffix.
                let start = (seq_len - q_len - (HY41_SWA_WINDOW as i32 - 1)).max(0);
                plan = AttnPlan {
                    k_pos_offset: start,
                    key_count: seq_len - start,
                    window: HY41_SWA_WINDOW as i32,
                    mask_mode: 0,
                    sel_idx: std::ptr::null(),
                    sel_count: std::ptr::null(),
                    sel_stride: 0,
                    q_positions: std::ptr::null(),
                    gathered: false,
                };
            }

            // Long DSA prefill (>HY41_ATTN_SEG_KEYS history): stream key segments with
            // FP32 online-softmax accumulation so attention gather/expand scratch stays
            // bounded (65,536 keys) instead of scaling with max_context.
            if is_dsa
                && plan.mask_mode == 2
                && !plan.gathered
                && q_len > 1
                && (plan.key_count as usize) > self.bufs.attn_cap_dsa
            {
                let total_keys = plan.key_count as usize;
                let seg_cap = self.bufs.attn_cap_dsa.max(1);
                let q_off = q_start * q_head_stride * 2;
                let q_ptr = self
                    .bufs
                    .d_q
                    .as_ptr()
                    .cast::<u8>()
                    .wrapping_add(q_off)
                    .cast();
                let sink_ptr = sink.as_typed_ptr::<f32>();
                let scale = 1.0 / (HY41_QK_HEAD as f32).sqrt();
                let dsa_heads = self.dims.local_dsa_heads;
                let seg_o_off = q_start * dsa_heads * HY41_V_HEAD * 4;
                let seg_ml_off = q_start * dsa_heads * 2;
                let seg_o_ptr = self
                    .bufs
                    .d_attn_seg_o
                    .as_mut_ptr()
                    .cast::<u8>()
                    .wrapping_add(seg_o_off)
                    .cast::<f32>();
                let seg_ml_ptr = self
                    .bufs
                    .d_attn_seg_ml
                    .as_mut_ptr()
                    .cast::<f32>()
                    .wrapping_add(seg_ml_off);
                let acc_o_ptr = self
                    .bufs
                    .d_attn_acc_o
                    .as_mut_ptr()
                    .cast::<f32>()
                    .wrapping_add(q_start * dsa_heads * HY41_V_HEAD);
                let acc_ml_ptr = self
                    .bufs
                    .d_attn_acc_ml
                    .as_mut_ptr()
                    .cast::<f32>()
                    .wrapping_add(seg_ml_off);
                let qpos_ptr = self
                    .bufs
                    .d_logical_positions
                    .as_ptr()
                    .cast::<i32>()
                    .wrapping_add(q_start);
                let gate_logits_out = self
                    .bufs
                    .d_gate
                    .as_ptr()
                    .cast::<u8>()
                    .wrapping_add(q_off)
                    .cast::<u16>();
                let out_u16 = self
                    .bufs
                    .d_attn_out
                    .as_mut_ptr()
                    .cast::<u8>()
                    .wrapping_add(q_off)
                    .cast::<u16>();
                let mut seg_start = 0usize;
                while seg_start < total_keys {
                    let seg_len = (total_keys - seg_start).min(seg_cap) as i32;
                    let seg_end = seg_start as i32 + seg_len;
                    self.kv_gather_latent(
                        il,
                        bt_ptr,
                        DeviceMutPtr::from_buf(&self.bufs.d_kv_gather),
                        seg_end,
                        seg_start as i32,
                        stream,
                    )?;
                    tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: self.bufs.d_kv_gather.as_ptr(),
                            dst: self.bufs.d_kv_cmpr_g.as_mut_ptr(),
                            num_rows: seg_len,
                            copy_cols: HY41_KV_LORA as i32,
                            src_stride: HY41_KV_LATENT as i32,
                            src_col_off: 0,
                            dst_stride: HY41_KV_LORA as i32,
                            dst_col_off: 0,
                        },
                        stream,
                    )?;
                    tensor_slice_copy_fp16(
                        &OnecatSliceCopyDesc {
                            src: self.bufs.d_kv_gather.as_ptr(),
                            dst: self.bufs.d_kv_kpe_g.as_mut_ptr(),
                            num_rows: seg_len,
                            copy_cols: HY41_QK_ROPE as i32,
                            src_stride: HY41_KV_LATENT as i32,
                            src_col_off: HY41_KV_LORA as i32,
                            dst_stride: HY41_QK_ROPE as i32,
                            dst_col_off: 0,
                        },
                        stream,
                    )?;
                    kv_b.forward(
                        sess,
                        DevicePtr::from_buf(&self.bufs.d_kv_cmpr_g),
                        DeviceMutPtr::from_buf(&self.bufs.d_kv_exp_dsa),
                        seg_len,
                        ws,
                        ws_bytes,
                        stream,
                    )?;
                    let ws_ptr = self.bufs.d_attn_prefill_ws.as_mut_ptr();
                    let ws_cap = self.bufs.d_attn_prefill_ws.len();
                    mla_sink_attn_prefill_seg_fp16(
                        &OnecatHy41MlaPrefillSegDesc {
                            q: q_ptr,
                            kv_b: self.bufs.d_kv_exp_dsa.as_ptr(),
                            k_pe: self.bufs.d_kv_kpe_g.as_ptr(),
                            sink: sink_ptr,
                            gate_logits: std::ptr::null(),
                            out: seg_o_ptr.cast(),
                            q_positions: qpos_ptr,
                            sel_idx: plan.sel_idx,
                            sel_count: plan.sel_count,
                            workspace: ws_ptr,
                            workspace_bytes: ws_cap,
                            num_tokens: q_len,
                            num_heads: local_heads as i32,
                            kv_len: seg_len,
                            sel_stride: plan.sel_stride,
                            qk_nope_dim: HY41_QK_NOPE as i32,
                            qk_rope_dim: HY41_QK_ROPE as i32,
                            v_head_dim: HY41_V_HEAD as i32,
                            k_pos_offset: seg_start as i32,
                            ring_len: 0,
                            window: 0,
                            mask_mode: 2,
                            scale,
                            seg_ml: seg_ml_ptr,
                            inject_sink: if seg_start == 0 { 1 } else { 0 },
                        },
                        stream,
                    )?;
                    attn_seg_accumulate_fp32(
                        &OnecatHy41AttnSegAccumDesc {
                            acc_o: acc_o_ptr,
                            acc_ml: acc_ml_ptr,
                            seg_o: seg_o_ptr as *const f32,
                            seg_ml: seg_ml_ptr,
                            rows: q_len,
                            heads: local_heads as i32,
                            dim: HY41_V_HEAD as i32,
                            reset: if seg_start == 0 { 1 } else { 0 },
                        },
                        stream,
                    )?;
                    seg_start += seg_len as usize;
                }
                attn_seg_finalize_fp16(
                    &OnecatHy41AttnSegFinalizeDesc {
                        acc_o: acc_o_ptr,
                        acc_ml: acc_ml_ptr,
                        gate_logits: gate_logits_out,
                        out: out_u16,
                        rows: q_len,
                        heads: local_heads as i32,
                        dim: HY41_V_HEAD as i32,
                    },
                    stream,
                )?;
                continue;
            }
            let cap = if is_dsa {
                self.bufs.attn_cap_dsa
            } else {
                self.bufs.attn_cap_swa
            };
            if plan.key_count <= 0 || plan.key_count as usize > cap {
                bail!(
                    "Hy4.1 attention key count {} out of capacity {cap} (layer {il}, seq {s})",
                    plan.key_count
                );
            }
            if !plan.gathered {
                self.kv_gather_latent(
                    il,
                    bt_ptr,
                    DeviceMutPtr::from_buf(&self.bufs.d_kv_gather),
                    seq_len,
                    plan.k_pos_offset,
                    stream,
                )?;
            }
            let key_count = plan.key_count;
            // Split gathered [key_count, 576] into kv_cmpr [key_count, 512] and k_pe [key_count, 64].
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.bufs.d_kv_gather.as_ptr(),
                    dst: self.bufs.d_kv_cmpr_g.as_mut_ptr(),
                    num_rows: key_count,
                    copy_cols: HY41_KV_LORA as i32,
                    src_stride: HY41_KV_LATENT as i32,
                    src_col_off: 0,
                    dst_stride: HY41_KV_LORA as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.bufs.d_kv_gather.as_ptr(),
                    dst: self.bufs.d_kv_kpe_g.as_mut_ptr(),
                    num_rows: key_count,
                    copy_cols: HY41_QK_ROPE as i32,
                    src_stride: HY41_KV_LATENT as i32,
                    src_col_off: HY41_KV_LORA as i32,
                    dst_stride: HY41_QK_ROPE as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
            // Expand kv_b_proj for the gathered keys -> [key_count, local_heads*448].
            let (kv_exp_ptr, exp_heads, exp_buf_len) = if is_dsa {
                (
                    DeviceMutPtr::from_buf(&self.bufs.d_kv_exp_dsa),
                    self.dims.local_dsa_heads,
                    self.bufs.d_kv_exp_dsa.len(),
                )
            } else {
                (
                    DeviceMutPtr::from_buf(&self.bufs.d_kv_exp_swa),
                    self.dims.local_swa_heads,
                    self.bufs.d_kv_exp_swa.len(),
                )
            };
            kv_b.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_kv_cmpr_g),
                kv_exp_ptr,
                key_count,
                ws,
                ws_bytes,
                stream,
            )?;
            let exp_row_bytes = exp_heads * HY41_KV_EXPAND * 2;
            if key_count as usize * exp_row_bytes > exp_buf_len {
                bail!("Hy4.1: kv_b expansion overflow (layer {il})");
            }
            let q_off = q_start * q_head_stride * 2;
            let q_ptr = self.bufs.d_q.as_ptr().cast::<u8>().wrapping_add(q_off).cast();
            let kv_b_ptr = kv_exp_ptr.as_const().as_ptr();
            let k_pe_ptr = self.bufs.d_kv_kpe_g.as_ptr();
            let sink_ptr = sink.as_typed_ptr::<f32>();
            let gate_ptr = self
                .bufs
                .d_gate
                .as_ptr()
                .cast::<u8>()
                .wrapping_add(q_start * gate_stride * 2)
                .cast();
            let out_ptr = self
                .bufs
                .d_attn_out
                .as_mut_ptr()
                .cast::<u8>()
                .wrapping_add(q_off)
                .cast();
            let scale = 1.0 / (HY41_QK_HEAD as f32).sqrt();
            // Use the tiled tensor-core kernel only for real prefill chunks. Small query blocks
            // (DFly MTP target verify: q_len = k+1 <= 8) stay on the scalar kernel so the target
            // verify pass computes the same per-row attention as the M=1 baseline decode; the
            // WMMA kernel's accumulation-order shift (~0.05-0.13 logprob) would otherwise flip
            // near-tie greedy tokens relative to non-speculative decoding.
            if q_len > super::dfly::DFLY_MAX_VERIFY as i32 {
                // Prefill / chunked prefill: tiled tensor-core MLA sink attention.
                let (ws_ptr, ws_bytes) = if plan.mask_mode == 2 {
                    let kv_abs_end = (plan.k_pos_offset + key_count) as usize;
                    let ws_words = kv_abs_end.div_ceil(64);
                    let qblocks = (q_len as usize).div_ceil(96);
                    // Row bitsets + per-(qblock,head) compact union bitsets.
                    let need = q_len as usize * ws_words * 8
                        + qblocks * (local_heads as usize) * ws_words * 8;
                    let cap = self.bufs.d_attn_prefill_ws.len();
                    if need > cap {
                        bail!(
                            "Hy4.1 prefill attention workspace {need} exceeds {cap} bytes (layer {il})"
                        );
                    }
                    (self.bufs.d_attn_prefill_ws.as_mut_ptr(), cap)
                } else {
                    (std::ptr::null_mut(), 0usize)
                };
                mla_sink_attn_prefill_fp16(
                    &OnecatMlaSinkAttnPrefillDesc {
                        q: q_ptr,
                        kv_b: kv_b_ptr,
                        k_pe: k_pe_ptr,
                        sink: sink_ptr,
                        gate_logits: gate_ptr,
                        out: out_ptr,
                        q_positions: plan.q_positions,
                        sel_idx: plan.sel_idx,
                        sel_count: plan.sel_count,
                        workspace: ws_ptr,
                        workspace_bytes: ws_bytes,
                        num_tokens: q_len,
                        num_heads: local_heads as i32,
                        kv_len: key_count,
                        sel_stride: plan.sel_stride,
                        qk_nope_dim: HY41_QK_NOPE as i32,
                        qk_rope_dim: HY41_QK_ROPE as i32,
                        v_head_dim: HY41_V_HEAD as i32,
                        k_pos_offset: plan.k_pos_offset,
                        ring_len: 0,
                        window: plan.window,
                        mask_mode: plan.mask_mode,
                        scale,
                    },
                    stream,
                )?;
            } else {
                // Decode (and 1-token chunks): scalar sink attention with device sel_count
                // (mask_mode=2 + iota/compact gather for sparse long-context decode).
                mla_sink_attn_fp16(
                    &OnecatMlaSinkAttnDesc {
                        q: q_ptr,
                        kv_b: kv_b_ptr,
                        k_pe: k_pe_ptr,
                        sink: sink_ptr,
                        gate_logits: gate_ptr,
                        out: out_ptr,
                        q_positions: plan.q_positions,
                        sel_idx: plan.sel_idx,
                        sel_count: plan.sel_count,
                        num_tokens: q_len,
                        num_heads: local_heads as i32,
                        kv_len: key_count,
                        sel_stride: plan.sel_stride,
                        qk_nope_dim: HY41_QK_NOPE as i32,
                        qk_rope_dim: HY41_QK_ROPE as i32,
                        v_head_dim: HY41_V_HEAD as i32,
                        k_pos_offset: plan.k_pos_offset,
                        ring_len: 0,
                        window: plan.window,
                        mask_mode: plan.mask_mode,
                        scale,
                    },
                    stream,
                )?;
            }
        }
        if indexer {
            self.dfly_capture_topk(
                il,
                num_tokens as usize,
                dfly_selected_seq_mask,
                stream,
            )?;
        }

        // 6. o_proj (row-parallel) -> TP all-reduce -> post_proj_norm
        o_proj.forward(
            sess,
            DevicePtr::from_buf(&self.bufs.d_attn_out),
            DeviceMutPtr::from_buf(&self.bufs.d_sub_out),
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )?;
        self.all_reduce_rms_norm_sub_out(comm, post_norm, num_tokens, hidden, stream)?;
        Ok(())
    }
}
