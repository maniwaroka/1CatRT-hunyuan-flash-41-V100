// onecat-loc-exempt: cohesive Hy4.1-flash DFly2.1 drafter state machine, target verify and MTP sync
impl super::Hy41FlashRank {
    /// Runs the DFly draft block for one sequence (its own anchor/rope-delta/bonus/slots and
    /// MTP batch slot state) and returns its sampled top-level draft token ids `[k]`.
    #[allow(clippy::too_many_arguments)]
    fn dfly_draft_forward(
        &self,
        sess: &Session,
        comm: Option<&onecat_ops::Comm>,
        k: usize,
        anchor: i32,
        rope_delta: i32,
        bonus: i32,
        slots: &[i32],
        mtp_slot: usize,
        bt_ptr: DevicePtr,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let d = self
            .dfly
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
        let b = &d.bufs;
        let w = &d.weights;
        let dims = &d.dims;
        let hidden = HY41_HIDDEN as i32;
        let local_heads = dims.local_heads as i32;
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();
        let h = HY41_HIDDEN;
        let v = HY41_VOCAB as i32;
        let eps = dims.eps;

        // 1. Draft input ids/positions/slots + block embeddings.
        let mut in_ids = [DFLY_MASK_TOKEN_ID; DFLY_MAX_VERIFY];
        in_ids[0] = bonus;
        for s in 1..k {
            in_ids[s] = DFLY_MASK_TOKEN_ID;
        }
        // `positions` are the logical attention-mask positions; `rope_positions` add the
        // 1D M-RoPE delta (VLM decode after an image prompt) for query / new k_pe rope.
        let (positions, rope_positions) =
            super::dfly::dfly_position_vectors(anchor, rope_delta, k);
        b.draft_in_ids.copy_from_host_slice(&in_ids, stream)?;
        b.draft_pos.copy_from_host_slice(&positions, stream)?;
        b.draft_rope_pos.copy_from_host_slice(&rope_positions, stream)?;
        b.draft_slots.copy_from_host_slice(&slots[..k], stream)?;
        embedding_lookup_fp16(
            DevicePtr::from_buf(&b.draft_in_ids),
            self.weights.embed_tokens,
            DeviceMutPtr::from_buf(&b.blocks),
            k as i32,
            hidden,
            v,
            stream,
        )?;

        // 2. fuse012: fused = eh_proj(cat(enorm(anchor_emb), hnorm(target_hidden))).
        //    target_hidden = d_dfly_h_prev (saved at the last accepted position).
        let norm = |input: DevicePtr,
                    weight: DevicePtr,
                    output: &DeviceBuffer,
                    rows: i32,
                    width: i32|
         -> Result<()> {
            rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: input.as_ptr(),
                    weight: weight.as_ptr(),
                    output: output.as_mut_ptr(),
                    num_tokens: rows,
                    hidden_size: width,
                    eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )
        };
        norm(
            DevicePtr::from_buf(&b.blocks),
            w.fusion.enorm,
            &b.fuse_e,
            1,
            hidden,
        )?;
        norm(
            DevicePtr::from_buf_offset(&b.h_prev, mtp_slot * HY41_HIDDEN * 2),
            w.fusion.hnorm,
            &b.fuse_h,
            1,
            hidden,
        )?;
        concat_2way_fp16(
            DevicePtr::from_buf(&b.fuse_e),
            DevicePtr::from_buf(&b.fuse_h),
            DeviceMutPtr::from_buf(&b.fuse_cat),
            1,
            hidden,
            hidden,
            stream,
        )?;
        w.fusion.eh_proj.forward(
            sess,
            DevicePtr::from_buf(&b.fuse_cat),
            DeviceMutPtr::from_buf(&b.fuse_out),
            1,
            ws,
            ws_bytes,
            stream,
        )?;
        // Host-side gate multiplies on the first min(3, k) block rows, plus (long context)
        // the 5-layer top-k snapshot used for reuse indices. Issue all D2H copies together and
        // wait with a single stream sync (was 2-3 separate syncs).
        let dense = anchor <= DFLY_DENSE_LIMIT;
        if !dense && d.host.topk_prev_layers[mtp_slot] != 0x1f {
            bail!(
                "DFly reuse indices unavailable for anchor {anchor} > {DFLY_DENSE_LIMIT} \
                 (mtp slot {mtp_slot} top-k snapshot layers captured={:#x}, expected 0x1f)",
                d.host.topk_prev_layers[mtp_slot]
            );
        }
        let rows_mod = k.min(3);
        let mut blocks_u16 = vec![0u16; rows_mod * h];
        let mut fused_u16 = vec![0u16; h];
        let mut topk_host = vec![0i32; if dense { 0 } else { DFLY_LAYERS * HY41_INDEX_MAX_SEL }];
        memcpy_d2h_slice_async(&mut blocks_u16, DevicePtr::from_buf(&b.blocks), stream)?;
        memcpy_d2h_slice_async(&mut fused_u16, DevicePtr::from_buf(&b.fuse_out), stream)?;
        if !dense {
            memcpy_d2h_slice_async(
                &mut topk_host,
                DevicePtr::from_buf_offset(
                    &b.topk_prev,
                    mtp_slot * DFLY_LAYERS * HY41_INDEX_MAX_SEL * 4,
                ),
                stream,
            )?;
        }
        stream_sync(stream)?;
        let mut blocks_host: Vec<f32> = blocks_u16.iter().map(|&x| f16_to_f32(x)).collect();
        let fused_host: Vec<f32> = fused_u16.iter().map(|&x| f16_to_f32(x)).collect();
        fuse012_apply(
            &mut blocks_host,
            k,
            h,
            &fused_host,
            &w.fusion.gate,
            &w.fusion.gate1,
            &w.fusion.gate2,
        );
        let blocks_out: Vec<u16> = blocks_host.iter().map(|&x| f32_to_f16(x)).collect();
        b.blocks.copy_from_host_slice(&blocks_out, stream)?;
        // The draft residual stream (`pre`) starts as the fused block embeddings.
        memcpy_d2d_async(
            DeviceMutPtr::from_buf(&b.pre),
            DevicePtr::from_buf(&b.blocks),
            k * h * 2,
            stream,
        )?;

        // 3. Draft layers. The dense reuse plan (anchor <= 2048) depends only on anchor/k, so
        // build and upload it once instead of repeating it in every layer.
        let dense_plan = if dense {
            Some(build_reuse_plan(anchor, k, None)?)
        } else {
            None
        };
        if let Some(plan) = dense_plan.as_ref() {
            b.union_pos.copy_from_host_slice(&plan.union_positions, stream)?;
        }
        let rope_cache = &self.bufs.rope_cache_dsa;
        let d_rope_positions = DevicePtr::from_buf(&b.draft_rope_pos);

        for li in 0..DFLY_LAYERS {
            let lw = &w.layers[li];
            let target_layer = DFLY_TARGET_LAYERS[li];
            // `pre` = hidden entering this layer; `res` = post-attention residual. The
            // previous layer already wrote `pre = mlp_out + post_attn_residual`, so no
            // hidden->residual copies are needed anywhere in the layer loop.
            norm(
                DevicePtr::from_buf(&b.pre),
                lw.input_layernorm,
                &b.normed,
                k as i32,
                hidden,
            )?;
            // ---- Attention ----
            lw.attn.q_a_proj.forward(
                sess,
                DevicePtr::from_buf(&b.normed),
                DeviceMutPtr::from_buf(&self.bufs.d_qr),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.bufs.d_qr.as_ptr(),
                    weight: lw.attn.q_a_layernorm.as_ptr(),
                    output: b.qr_norm.as_mut_ptr(),
                    num_tokens: k as i32,
                    hidden_size: HY41_Q_LORA as i32,
                    eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            lw.attn.q_b_proj.forward(
                sess,
                DevicePtr::from_buf(&b.qr_norm),
                DeviceMutPtr::from_buf(&self.bufs.d_q),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.bufs.d_q.as_mut_ptr(),
                    cos_sin_cache: rope_cache.as_ptr().cast::<f32>(),
                    positions: d_rope_positions.as_typed_ptr(),
                    num_tokens: k as i32,
                    num_heads: local_heads,
                    head_dim: HY41_QK_HEAD as i32,
                    max_position: self.bufs.max_positions as i32,
                    pos_offset: 0,
                    inverse: false,
                },
                stream,
            )?;
            lw.attn.kv_cmpr_proj.forward(
                sess,
                DevicePtr::from_buf(&b.normed),
                DeviceMutPtr::from_buf(&self.bufs.d_kv_cmpr),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.bufs.d_kv_cmpr.as_ptr(),
                    weight: lw.attn.kv_a_layernorm.as_ptr(),
                    output: b.qr_norm.as_mut_ptr(),
                    num_tokens: k as i32,
                    hidden_size: HY41_KV_LORA as i32,
                    eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            lw.attn.k_pe_proj.forward(
                sess,
                DevicePtr::from_buf(&b.normed),
                DeviceMutPtr::from_buf(&self.bufs.d_kpe),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.bufs.d_kpe.as_mut_ptr(),
                    cos_sin_cache: rope_cache.as_ptr().cast::<f32>(),
                    positions: d_rope_positions.as_typed_ptr(),
                    num_tokens: k as i32,
                    num_heads: 1,
                    head_dim: HY41_QK_ROPE as i32,
                    max_position: self.bufs.max_positions as i32,
                    pos_offset: 0,
                    inverse: false,
                },
                stream,
            )?;
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: b.qr_norm.as_ptr(),
                    dst: self.bufs.d_kv_latent.as_mut_ptr(),
                    num_rows: k as i32,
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
                    num_rows: k as i32,
                    copy_cols: HY41_QK_ROPE as i32,
                    src_stride: HY41_QK_ROPE as i32,
                    src_col_off: 0,
                    dst_stride: HY41_KV_LATENT as i32,
                    dst_col_off: HY41_KV_LORA as i32,
                },
                stream,
            )?;
            // Write the draft latent rows into the aliased target layer's KV slots.
            self.kv_scatter_latent(
                target_layer,
                DevicePtr::from_buf(&self.bufs.d_kv_latent),
                DevicePtr::from_buf(&b.draft_slots),
                k as i32,
                stream,
            )?;
            lw.attn.linear_gate.forward(
                sess,
                DevicePtr::from_buf(&b.normed),
                DeviceMutPtr::from_buf(&self.bufs.d_gate),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;

            // Reuse indices: target top-k history + causal block.
            let snapshot = if dense {
                None
            } else {
                Some(&topk_host[li * HY41_INDEX_MAX_SEL..(li + 1) * HY41_INDEX_MAX_SEL])
            };
            let plan_owned;
            let plan = if let Some(p) = dense_plan.as_ref() {
                p
            } else {
                plan_owned = build_reuse_plan(anchor, k, snapshot)?;
                &plan_owned
            };
            let u = plan.union_positions.len();
            if u == 0 || u > DFLY_UNION_CAP {
                bail!("DFly union keys {u} out of 1..={DFLY_UNION_CAP}");
            }
            if !dense {
                b.union_pos.copy_from_host_slice(&plan.union_positions, stream)?;
                b.sel_idx.copy_from_host_slice(&plan.sel_idx, stream)?;
                b.sel_count.copy_from_host_slice(&plan.sel_count, stream)?;
            }
            self.kv_gather_sparse_latent(
                target_layer,
                bt_ptr,
                DevicePtr::from_buf(&b.union_pos),
                DeviceMutPtr::from_buf(&self.bufs.d_kv_gather),
                u as i32,
                stream,
            )?;
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.bufs.d_kv_gather.as_ptr(),
                    dst: self.bufs.d_kv_cmpr_g.as_mut_ptr(),
                    num_rows: u as i32,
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
                    num_rows: u as i32,
                    copy_cols: HY41_QK_ROPE as i32,
                    src_stride: HY41_KV_LATENT as i32,
                    src_col_off: HY41_KV_LORA as i32,
                    dst_stride: HY41_QK_ROPE as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
            let exp_row_bytes = local_heads as usize * HY41_KV_EXPAND * 2;
            if u * exp_row_bytes > self.bufs.d_kv_exp_dsa.len() {
                bail!("DFly kv_b expansion overflow (layer {li}, keys {u})");
            }
            lw.attn.kv_b_proj.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_kv_cmpr_g),
                DeviceMutPtr::from_buf(&self.bufs.d_kv_exp_dsa),
                u as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            mla_sink_attn_fp16(
                &OnecatMlaSinkAttnDesc {
                    q: self.bufs.d_q.as_ptr().cast(),
                    kv_b: self.bufs.d_kv_exp_dsa.as_ptr().cast(),
                    k_pe: self.bufs.d_kv_kpe_g.as_ptr().cast(),
                    sink: lw.attn.sink.as_typed_ptr::<f32>(),
                    gate_logits: self.bufs.d_gate.as_ptr().cast(),
                    out: self.bufs.d_attn_out.as_mut_ptr().cast(),
                    q_positions: if plan.dense {
                        b.draft_pos.as_ptr().cast::<i32>()
                    } else {
                        std::ptr::null()
                    },
                    sel_idx: if plan.dense {
                        std::ptr::null()
                    } else {
                        b.sel_idx.as_ptr().cast::<i32>()
                    },
                    sel_count: if plan.dense {
                        std::ptr::null()
                    } else {
                        b.sel_count.as_ptr().cast::<i32>()
                    },
                    num_tokens: k as i32,
                    num_heads: local_heads,
                    kv_len: u as i32,
                    sel_stride: if plan.dense { 0 } else { DFLY_SEL_STRIDE as i32 },
                    qk_nope_dim: HY41_QK_NOPE as i32,
                    qk_rope_dim: HY41_QK_ROPE as i32,
                    v_head_dim: HY41_V_HEAD as i32,
                    k_pos_offset: 0,
                    ring_len: 0,
                    window: 0,
                    mask_mode: if plan.dense { 0 } else { 2 },
                    scale: 1.0 / (HY41_QK_HEAD as f32).sqrt(),
                },
                stream,
            )?;

            // o_proj -> all-reduce -> post_proj_norm -> residual add.
            lw.attn.o_proj.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_attn_out),
                DeviceMutPtr::from_buf(&self.bufs.d_sub_out),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            self.all_reduce_fp16(
                comm,
                DevicePtr::from_buf(&self.bufs.d_sub_out),
                DeviceMutPtr::from_buf(&self.bufs.d_ar_out),
                k * h,
                stream,
            )?;
            rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.bufs.d_ar_out.as_ptr(),
                    weight: lw.attn.post_proj_norm.as_ptr(),
                    output: self.bufs.d_sub_out.as_mut_ptr(),
                    num_tokens: k as i32,
                    hidden_size: hidden,
                    eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            // post-attention residual: res = attn_out + pre.
            add_fp16(
                DevicePtr::from_buf(&self.bufs.d_sub_out),
                DevicePtr::from_buf(&b.pre),
                DeviceMutPtr::from_buf(&b.res),
                (k * h) as i64,
                stream,
            )?;
            // ---- Dense MLP (SwiGLU 9216, no clamp, no post-norm) ----
            norm(
                DevicePtr::from_buf(&b.res),
                lw.post_attention_layernorm,
                &b.normed,
                k as i32,
                hidden,
            )?;
            lw.mlp_gate.forward(
                sess,
                DevicePtr::from_buf(&b.normed),
                DeviceMutPtr::from_buf(&self.bufs.d_dense_h),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            lw.mlp_up.forward(
                sess,
                DevicePtr::from_buf(&b.normed),
                DeviceMutPtr::from_buf(&self.bufs.d_dense_up),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            let inter = dims.inter_local as i32;
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.bufs.d_dense_h.as_ptr(),
                    dst: self.bufs.d_dense_gate_up.as_mut_ptr(),
                    num_rows: k as i32,
                    copy_cols: inter,
                    src_stride: inter,
                    src_col_off: 0,
                    dst_stride: 2 * inter,
                    dst_col_off: 0,
                },
                stream,
            )?;
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: self.bufs.d_dense_up.as_ptr(),
                    dst: self.bufs.d_dense_gate_up.as_mut_ptr(),
                    num_rows: k as i32,
                    copy_cols: inter,
                    src_stride: inter,
                    src_col_off: 0,
                    dst_stride: 2 * inter,
                    dst_col_off: inter,
                },
                stream,
            )?;
            silu_and_mul_fp16(
                DevicePtr::from_buf(&self.bufs.d_dense_gate_up),
                DeviceMutPtr::from_buf(&self.bufs.d_dense_h),
                k as i32,
                inter,
                0.0,
                stream,
            )?;
            lw.mlp_down.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_dense_h),
                DeviceMutPtr::from_buf(&b.mlp),
                k as i32,
                ws,
                ws_bytes,
                stream,
            )?;
            self.all_reduce_fp16(
                comm,
                DevicePtr::from_buf(&b.mlp),
                DeviceMutPtr::from_buf(&b.h),
                k * h,
                stream,
            )?;
            // Next layer hidden = mlp output + post-attention residual (`pre` reused).
            add_fp16(
                DevicePtr::from_buf(&b.h),
                DevicePtr::from_buf(&b.res),
                DeviceMutPtr::from_buf(&b.pre),
                (k * h) as i64,
                stream,
            )?;
        }
        // 4. Final residual (`pre` already holds last mlp + residual) + final_norm.
        norm(
            DevicePtr::from_buf(&b.pre),
            w.final_norm,
            &b.final_h,
            k as i32,
            hidden,
        )?;

        // 5. Base logits for all k positions in one LM-head GEMM.
        self.weights.lm_head.forward(
            sess,
            DevicePtr::from_buf(&b.final_h),
            DeviceMutPtr::from_buf(&b.logits_base),
            k as i32,
            ws,
            ws_bytes,
            stream,
        )?;

        // 6. Sequential logit-correction + greedy draft sampling, fully device-resident.
        // Hidden norm for all k slots once (was one RMSNorm per slot).
        norm(
            DevicePtr::from_buf(&b.final_h),
            w.lc.hidden_norm,
            &b.normed,
            k as i32,
            hidden,
        )?;
        for s in 0..k {
            let prev_tok = if s == 0 {
                DevicePtr::from_buf(&b.draft_in_ids)
            } else {
                DevicePtr::from_buf(&b.draft_ids).elem_add::<i32>(s - 1)
            };
            embedding_lookup_fp16(
                prev_tok,
                self.weights.embed_tokens,
                DeviceMutPtr::from_buf(&b.embed_prev),
                1,
                hidden,
                v,
                stream,
            )?;
            norm(
                DevicePtr::from_buf(&b.embed_prev),
                w.lc.embed_norm,
                &b.lc_en,
                1,
                hidden,
            )?;
            concat_2way_fp16(
                DevicePtr::from_buf(&b.normed).elem_add::<u16>(s * h),
                DevicePtr::from_buf(&b.lc_en),
                DeviceMutPtr::from_buf(&b.lc_cat),
                1,
                hidden,
                hidden,
                stream,
            )?;
            // m=1: write gate/up straight into the two contiguous halves of `lc_gu`
            // (row-major [1, 6144] == [gate(3072) | up(3072)]); no slice copies needed.
            w.lc.gate_proj.forward(
                sess,
                DevicePtr::from_buf(&b.lc_cat),
                DeviceMutPtr::from_buf_offset(&b.lc_gu, 0),
                1,
                ws,
                ws_bytes,
                stream,
            )?;
            w.lc.up_proj.forward(
                sess,
                DevicePtr::from_buf(&b.lc_cat),
                DeviceMutPtr::from_buf_offset(&b.lc_gu, DFLY_LC_INTER * 2),
                1,
                ws,
                ws_bytes,
                stream,
            )?;
            silu_and_mul_fp16(
                DevicePtr::from_buf(&b.lc_gu),
                DeviceMutPtr::from_buf(&b.lc_h),
                1,
                DFLY_LC_INTER as i32,
                0.0,
                stream,
            )?;
            w.lc.down_slots[s].forward(
                sess,
                DevicePtr::from_buf(&b.lc_h),
                DeviceMutPtr::from_buf(&b.lc_low),
                1,
                ws,
                ws_bytes,
                stream,
            )?;
            w.lc.out_proj.forward(
                sess,
                DevicePtr::from_buf(&b.lc_low),
                DeviceMutPtr::from_buf(&b.delta),
                1,
                ws,
                ws_bytes,
                stream,
            )?;
            add_fp16(
                DevicePtr::from_buf(&b.logits_base).elem_add::<u16>(s * HY41_VOCAB),
                DevicePtr::from_buf(&b.delta),
                DeviceMutPtr::from_buf(&b.corr),
                HY41_VOCAB as i64,
                stream,
            )?;
            argmax_fp16(
                DevicePtr::from_buf(&b.corr),
                DeviceMutPtr::from_buf(&b.draft_ids).elem_add::<i32>(s),
                1,
                v,
                false,
                stream,
            )?;
        }

        // 7. Make draft tokens identical across TP ranks, then read to host.
        if self.tp_size > 1
            && let Some(comm) = comm
        {
            onecat_ops::comm::broadcast(
                comm,
                DeviceMutPtr::from_buf(&b.draft_ids),
                k * 4,
                0,
                stream,
            )?;
        }
        let mut host = vec![0i32; k];
        b.draft_ids.copy_to_host_slice(&mut host, stream)?;
        stream_sync(stream)?;
        Ok(host)
    }

    /// `execute_mtp_round` for DFly: draft block -> target verify on `[bonus, drafts...]`.
    pub(super) fn dfly_execute_round(
        &mut self,
        sess: &Session,
        comm: Option<&onecat_ops::Comm>,
        round: &crate::MtpRoundInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let Some(d) = self.dfly.as_ref() else {
            bail!("DFly execute_mtp_round called without DFly state");
        };
        let actual_b = round.num_seqs.max(0) as usize;
        if actual_b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if actual_b > DFLY_MAX_BATCH {
            bail!(
                "DFly supports max batch {DFLY_MAX_BATCH} (got {actual_b}); lower --max-concurrency"
            );
        }
        let k = round.mtp_steps.max(0) as usize;
        if k == 0 || k > d.dims.steps || k > DFLY_MAX_STEPS {
            bail!(
                "DFly draft width k={k} out of 1..={}",
                d.dims.steps.min(DFLY_MAX_STEPS)
            );
        }
        let num_verify = k + 1;
        let total = actual_b * num_verify;
        if round.base_kv_lens.len() < actual_b
            || round.last_accepted_tokens.len() < actual_b
            || round.state_slots.len() < actual_b
            || round.mtp_seq_slots.len() < actual_b
        {
            bail!(
                "DFly round metadata shorter than batch {actual_b}: anchors={} bonuses={} state_slots={} mtp_slots={}",
                round.base_kv_lens.len(),
                round.last_accepted_tokens.len(),
                round.state_slots.len(),
                round.mtp_seq_slots.len()
            );
        }
        if round.verify_slot_mapping.len() < total {
            bail!("DFly round verify_slot_mapping {} < batch*verify {total}", round.verify_slot_mapping.len());
        }
        if round.out_state_slots.len() < total {
            bail!("DFly round out_state_slots {} < batch*verify {total}", round.out_state_slots.len());
        }
        let rope_deltas: Vec<i32> = (0..actual_b)
            .map(|b| round.rope_pos_deltas.get(b).copied().unwrap_or(0))
            .collect();
        if actual_b > 1 && rope_deltas.iter().any(|&delta| delta != 0) {
            bail!("DFly multimodal (M-RoPE delta) rounds support batch=1 only");
        }
        for b in 0..actual_b {
            let anchor = round.base_kv_lens[b];
            if anchor < 0 {
                bail!("DFly anchor {anchor} is negative (seq {b})");
            }
            if anchor + rope_deltas[b] < 0 {
                bail!(
                    "DFly verify rope positions would be negative (anchor={anchor}, delta={}, seq {b})",
                    rope_deltas[b]
                );
            }
            if rope_deltas[b] != 0
                && (!self.mrope_pool_active || self.mrope_pool_table.is_none())
            {
                bail!(
                    "DFly VLM verify requires a prefill-staged MRoPE pool table (delta={}, seq {b})",
                    rope_deltas[b]
                );
            }
        }
        let src_stride = round.max_blocks_per_seq.max(1) as usize;
        let dst_stride = self.bufs.max_blocks_per_seq;
        let bt_needed = actual_b * src_stride;
        if round.block_table.len() < bt_needed {
            bail!(
                "DFly round block_table {} < batch*max_blocks {bt_needed}",
                round.block_table.len()
            );
        }
        // Padded block table (runner stride) for draft gathers + verify forward metadata.
        let mut padded_bt = vec![-1i32; actual_b * dst_stride];
        for b in 0..actual_b {
            let src = &round.block_table[b * src_stride..(b + 1) * src_stride];
            let copy = src_stride.min(dst_stride);
            padded_bt[b * dst_stride..b * dst_stride + copy].copy_from_slice(&src[..copy]);
        }
        self.bufs
            .d_block_table_padded
            .copy_from_host_slice(&padded_bt, stream)?;

        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.mark_start(sess, stream)?;
        }
        // 1. Draft block + logit correction per sequence (5-layer draft is small; run each
        //    sequence on its own MTP slot state, then batch the 42-layer target verify below).
        let mut drafts_all = Vec::with_capacity(actual_b * k);
        for b in 0..actual_b {
            let anchor = round.base_kv_lens[b];
            let bonus = round.last_accepted_tokens[b];
            let slot = round.mtp_seq_slots[b];
            if slot < 0 || slot as usize >= DFLY_MAX_BATCH {
                bail!("DFly round seq {b} has invalid mtp_seq_slot {slot}");
            }
            let slots_b = &round.verify_slot_mapping[b * num_verify..b * num_verify + k];
            let bt_ptr = DevicePtr::from_buf(&self.bufs.d_block_table_padded)
                .byte_add(b * dst_stride * 4);
            let drafts_b = self.dfly_draft_forward(
                sess,
                comm,
                k,
                anchor,
                rope_deltas[b],
                bonus,
                slots_b,
                slot as usize,
                bt_ptr,
                stream,
            )?;
            drafts_all.extend_from_slice(&drafts_b);
        }
        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.mark_after_draft(stream)?;
        }

        // 2. Target verify forward on `[bonus, draft_0 .. draft_{k-1}]` for every sequence in
        //    one multi-sequence step (batching both verifies amortizes the weight reads).
        let state_slots_round: Vec<i32> = round.state_slots[..actual_b].to_vec();
        let mut pre_banks: Vec<Option<usize>> = Vec::with_capacity(actual_b);
        for b in 0..actual_b {
            let slot = state_slots_round[b];
            let seq_id = self.indexer_pending_seq_ids.get(b).copied();
            let bank = if self.indexer_enabled() && slot >= 0 {
                let bank = if let Some(seq_id) = seq_id {
                    self.bind_indexer_seq(seq_id, slot, &state_slots_round)?
                } else {
                    self.ensure_indexer_bank_for_slot(slot, &state_slots_round)?;
                    self.indexer_bank_for_slot(slot).ok_or_else(|| {
                        anyhow::anyhow!("Hy4.1 DFly verify lost its IndexPool bank (seq {b})")
                    })?
                };
                for &out_slot in &round.out_state_slots[b * num_verify..(b + 1) * num_verify] {
                    if out_slot >= 0 {
                        self.bind_indexer_slot(out_slot, bank)?;
                    }
                }
                Some(bank)
            } else {
                None
            };
            pre_banks.push(bank);
        }
        let mtp_slots_round: Vec<i32> = round.mtp_seq_slots[..actual_b].to_vec();
        let mut pending_seqs = Vec::with_capacity(actual_b);
        for b in 0..actual_b {
            let slot = state_slots_round[b];
            let pre_bank = pre_banks[b];
            let pre_indexer = pre_bank.and_then(|bank| self.indexer_banks.get(bank).copied());
            let pre_engram = if slot >= 0 && (slot as usize) < self.engram_hist.len() {
                self.engram_hist[slot as usize]
            } else {
                [-1i32; 3]
            };
            pending_seqs.push(super::dfly::VerifySeqPending {
                bonus: round.last_accepted_tokens[b],
                pre_indexer,
                pre_bank,
                engram_slot: slot,
                out_slots: round.out_state_slots[b * num_verify..(b + 1) * num_verify]
                    .to_vec(),
                pre_engram,
                pool_delta: rope_deltas[b],
                topk_layers_captured: 0,
                ik_layers_captured: 0,
                pre_tail_layers_captured: 0,
            });
        }
        {
            let d = self
                .dfly
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
            d.host.verify_pending = Some(super::dfly::VerifyPending {
                k,
                num_verify,
                batch: actual_b,
                seqs: pending_seqs,
            });
        }

        let mut ver_tokens: Vec<i32> = Vec::with_capacity(total);
        let mut ver_positions: Vec<i32> = Vec::with_capacity(total);
        let mut ver_logical: Vec<i32> = Vec::with_capacity(total);
        let mut slots_all: Vec<i32> = Vec::with_capacity(total);
        let mut seq_lens: Vec<i32> = Vec::with_capacity(actual_b);
        let mut query_start_loc: Vec<i32> = Vec::with_capacity(actual_b + 1);
        query_start_loc.push(0);
        for b in 0..actual_b {
            let anchor = round.base_kv_lens[b];
            let (logical, positions) =
                super::dfly::dfly_position_vectors(anchor, rope_deltas[b], num_verify);
            ver_tokens.push(round.last_accepted_tokens[b]);
            ver_tokens.extend_from_slice(&drafts_all[b * k..(b + 1) * k]);
            ver_logical.extend_from_slice(&logical);
            ver_positions.extend_from_slice(&positions);
            slots_all.extend_from_slice(
                &round.verify_slot_mapping[b * num_verify..(b + 1) * num_verify],
            );
            seq_lens.push(anchor + num_verify as i32);
            query_start_loc.push(((b + 1) * num_verify) as i32);
        }
        let max_kv_len = seq_lens.iter().copied().max().unwrap_or(0);
        let logit_rows: Vec<i32> = (0..total as i32).collect();
        let step = crate::StepInput {
            token_ids: ver_tokens.clone(),
            positions: ver_positions.clone(),
            slot_mapping: slots_all.clone(),
            block_table: padded_bt.clone(),
            max_blocks_per_seq: dst_stride as i32,
            seq_lens: seq_lens.clone(),
            query_start_loc: query_start_loc.clone(),
            state_slots: state_slots_round.clone(),
            reset_state_slots: Vec::new(),
            logit_token_indices: logit_rows.clone(),
            num_seqs: actual_b as i32,
            num_tokens: total as i32,
            max_q_len: num_verify as i32,
            max_kv_len,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: mtp_slots_round.clone(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: vec![[-1i32; 3]; actual_b],
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        };
        self.bufs.step_io.validate_step(&step)?;
        self.bufs.step_io.upload_step(&step, |s| s, stream)?;
        self.bufs
            .d_logical_positions
            .copy_from_host_slice(&ver_logical, stream)?;
        self.step_meta = super::buffers::StepMeta {
            num_seqs: actual_b,
            num_tokens: total,
            max_blocks_per_seq: dst_stride,
            token_ids: ver_tokens.clone(),
            positions: ver_positions.clone(),
            seq_lens: seq_lens.clone(),
            query_start_loc: query_start_loc.clone(),
            block_table: padded_bt,
            state_slots: state_slots_round,
            engram_prefix_seeds: vec![[-1i32; 3]; actual_b],
            logical_positions: ver_logical,
            vision_inputs: Vec::new(),
            mrope_rope_stride: 0,
            pool_delta: rope_deltas[0],
            mtp_seq_slots: mtp_slots_round,
        };
        self.forward_impl(sess, comm, Some(&logit_rows), stream)?;
        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.mark_after_verify(stream)?;
        }

        // 3. Rank 0 reads target greedy argmax for all verify rows (`[batch][k+1]`).
        let mut verify_host = Vec::new();
        if self.rank == 0 {
            let d = self
                .dfly
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
            argmax_fp16(
                DevicePtr::from_buf(&self.bufs.d_logits),
                DeviceMutPtr::from_buf(&d.bufs.verify_ids),
                total as i32,
                HY41_VOCAB as i32,
                false,
                stream,
            )?;
            let mut v = vec![0i32; total];
            d.bufs.verify_ids.copy_to_host_slice(&mut v, stream)?;
            stream_sync(stream)?;
            verify_host = v;
        }
        if self.rank == 0 {
            Ok((drafts_all, verify_host))
        } else {
            Ok((Vec::new(), Vec::new()))
        }
    }

    /// `execute_mtp_sync` for DFly: save the accepted row's target hidden + top-k snapshot for the
    /// next round and roll the IndexPool / Engram rolling state back to the accepted prefix.
    pub(super) fn dfly_execute_sync(
        &mut self,
        sync: &crate::MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(pending) = self.dfly.as_mut().and_then(|d| d.host.verify_pending.take()) else {
            return Ok(());
        };
        let k = pending.k;
        let num_verify = pending.num_verify;
        let b = sync.num_seqs.max(0) as usize;
        if b == 0 || pending.batch == 0 {
            return Ok(());
        }
        if b != pending.batch {
            bail!(
                "DFly sync num_seqs {b} != verify batch {}",
                pending.batch
            );
        }
        let batch = pending.batch.min(DFLY_MAX_BATCH);
        let mut accepts: Vec<usize> = Vec::with_capacity(b);
        for i in 0..batch {
            let j = sync
                .accept_indices
                .get(i)
                .copied()
                .unwrap_or(0)
                .clamp(0, k as i32) as usize;
            accepts.push(j);
        }
        let h_row_bytes = HY41_HIDDEN * 2;
        let idx_row_bytes = HY41_INDEX_MAX_SEL * 4;
        {
            let d = self
                .dfly
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
            for i in 0..batch {
                let seq = &pending.seqs[i];
                let j = accepts[i];
                let sync_slot = sync.mtp_seq_slots.get(i).copied().unwrap_or(-1);
                if sync_slot < 0 {
                    continue;
                }
                if sync_slot as usize >= DFLY_MAX_BATCH {
                    bail!("DFly mtp_seq_slot {sync_slot} >= max batch {DFLY_MAX_BATCH}");
                }
                let slot = sync_slot as usize;
                let cap_row = i * num_verify + j;
                let h_src = DevicePtr::from_buf_offset(&d.bufs.h_rows, cap_row * h_row_bytes);
                let h_dst =
                    DeviceMutPtr::from_buf_offset(&d.bufs.h_prev, slot * h_row_bytes);
                memcpy_d2d_async(h_dst, h_src, h_row_bytes, stream)?;
                if seq.topk_layers_captured == 0x1f {
                    for layer in 0..DFLY_LAYERS {
                        let src = DevicePtr::from_buf_offset(
                            &d.bufs.topk_rows,
                            (layer * DFLY_MAX_VERIFY_TOTAL + cap_row) * idx_row_bytes,
                        );
                        let dst = DeviceMutPtr::from_buf_offset(
                            &d.bufs.topk_prev,
                            (slot * DFLY_LAYERS + layer) * idx_row_bytes,
                        );
                        memcpy_d2d_async(dst, src, idx_row_bytes, stream)?;
                    }
                    d.host.topk_prev_layers[slot] = 0x1f;
                } else {
                    d.host.topk_prev_layers[slot] = 0;
                }
            }
        }
        for i in 0..batch {
            let seq = &pending.seqs[i];
            let j = accepts[i];
            let accepted = j + 1;
            let out_slot = seq
                .out_slots
                .get(j)
                .copied()
                .filter(|&s| s >= 0)
                .unwrap_or(seq.engram_slot);
            if out_slot >= 0 && (out_slot as usize) < self.engram_hist.len() {
                let mut hist = seq.pre_engram;
                hist = [hist[1], hist[2], seq.bonus];
                let row_base = i * (k + 1);
                for t in 0..j {
                    if let Some(&tok) = sync.sync_tokens.get(row_base + t) {
                        hist = [hist[1], hist[2], tok];
                    }
                }
                self.engram_hist[out_slot as usize] = hist;
            }
            // IndexPool rollback: rebuild the persistent pool/tail state for the accepted prefix.
            if let Some(pre) = seq.pre_indexer {
                if accepted < num_verify {
                    self.dfly_rebuild_indexer_state(pre, accepted, &pending, i, stream)?;
                } else if accepted == num_verify {
                    if let Some(bank) = seq.pre_bank
                        && let Some(st) = self.indexer_banks.get(bank)
                        && st.next_pos != pre.next_pos + accepted
                    {
                        bail!(
                            "DFly verify IndexPool state mismatch (seq {i}): next_pos={} expected {}",
                            st.next_pos,
                            pre.next_pos + accepted
                        );
                    }
                }
            }
            if let Some(bank) = seq.pre_bank
                && out_slot >= 0
            {
                self.bind_indexer_slot(out_slot, bank)?;
            }
        }
        Ok(())
    }

    fn dfly_rebuild_indexer_state(
        &mut self,
        pre: super::types::IndexerState,
        accepted: usize,
        pending: &VerifyPending,
        seq_idx: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let seq_pending = pending
            .seqs
            .get(seq_idx)
            .ok_or_else(|| anyhow::anyhow!("DFly rollback missing pending seq {seq_idx}"))?;
        if seq_pending.ik_layers_captured != 0x0fff
            || seq_pending.pre_tail_layers_captured != 0x0fff
        {
            bail!(
                "DFly IndexPool rollback requires all 12 DSA layers (seq {seq_idx}, ik={:#x}, pre_tail={:#x})",
                seq_pending.ik_layers_captured,
                seq_pending.pre_tail_layers_captured
            );
        }
        let d = self.dfly.as_ref().ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFly rollback requires IndexPool buffers"))?;
        let bank = seq_pending
            .pre_bank
            .ok_or_else(|| anyhow::anyhow!("DFly rollback requires an IndexPool bank"))?;
        let hd = HY41_INDEX_HEAD_DIM;
        let row_bytes = hd * 2;
        let tail_count = pre.tail_count;
        let total = tail_count + accepted;
        let groups = total / HY41_INDEX_KPOOL;
        let rem = total % HY41_INDEX_KPOOL;
        if pre.n_pools + groups > ib.max_pools {
            bail!(
                "DFly IndexPool rollback overflow: n_pools={} + groups={groups} > max_pools={}",
                pre.n_pools,
                ib.max_pools
            );
        }
        for (slot, &il) in HY41_DSA_LAYERS.iter().enumerate() {
            let iw = self.weights.layers[il]
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DFly rollback missing indexer weights layer {il}"))?;
            let iw = *iw;
            if tail_count > 0 {
                let src = DevicePtr::from_buf_offset(
                    &d.bufs.pre_tail,
                    (seq_idx * HY41_DSA_LAYERS.len() + slot)
                        * HY41_INDEX_KPOOL
                        * row_bytes,
                );
                tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: src.as_ptr(),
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
            let ik_src = DevicePtr::from_buf_offset(
                &d.bufs.ik_rows,
                (seq_idx * HY41_DSA_LAYERS.len() + slot)
                    * DFLY_MAX_VERIFY
                    * row_bytes,
            );
            let ext_dst = DeviceMutPtr::from_buf_offset(&ib.d_idx_ik_ext, tail_count * row_bytes);
            tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: ik_src.as_ptr(),
                    dst: ext_dst.as_mut_ptr(),
                    num_rows: accepted as i32,
                    copy_cols: hd as i32,
                    src_stride: hd as i32,
                    src_col_off: 0,
                    dst_stride: hd as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
            if groups > 0 {
                let pooled_off =
                    ib.pooled_layer_offset_bytes(bank, slot) + pre.n_pools * hd * 2;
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
                        pool_start_index: pre.n_pools as i32,
                        max_position: self.bufs.max_positions as i32,
                        eps: self.dims.eps,
                    },
                    stream,
                )?;
                if self.mrope_pool_active {
                    if let Some(ref tab) = self.mrope_pool_table {
                        onecat_ops::vision::hy41_indexer_pool_mrope_fix_fp16(
                            DeviceMutPtr::from_buf_offset(&ib.d_idx_pooled, pooled_off),
                            DevicePtr::from_buf(&self.bufs.rope_cache_dsa),
                            DevicePtr::from_buf(tab),
                            self.mrope_pool_tab_len as i32,
                            self.mrope_pool_tab_len as i32,
                            seq_pending.pool_delta,
                            self.bufs.max_positions as i32,
                            pre.n_pools as i32,
                            groups as i32,
                            stream,
                        )?;
                    }
                }
            }
            if rem > 0 {
                let src_off = groups * HY41_INDEX_KPOOL * row_bytes;
                let dst_off = ib.tail_layer_offset_bytes(bank, slot);
                let src = DevicePtr::from_buf_offset(&ib.d_idx_ik_ext, src_off);
                let dst = DeviceMutPtr::from_buf_offset(&ib.d_idx_tail_ik, dst_off);
                tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: src.as_ptr(),
                        dst: dst.as_mut_ptr(),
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
        }
        let new_state = super::types::IndexerState {
            n_pools: pre.n_pools + groups,
            tail_count: rem,
            next_pos: pre.next_pos + accepted,
        };
        if let Some(state) = self.indexer_banks.get_mut(bank) {
            *state = new_state;
        }
        Ok(())
    }

    /// Saves the per-sequence draft state (last prefill token's target hidden + top-k snapshot)
    /// after a target prefill chunk finishes. Called from `ModelRunner::mtp_prefill_sync`.
    pub(super) fn dfly_prefill_sync(
        &mut self,
        _input: &crate::StepInput,
        _stream: OnecatStream,
    ) -> Result<()> {
        // Captured hidden/top-k draft snapshots are saved per MTP slot by `dfly_after_forward`
        // for every MTP-eligible sequence in the step, so no post-sample copy is needed here.
        Ok(())
    }

}
