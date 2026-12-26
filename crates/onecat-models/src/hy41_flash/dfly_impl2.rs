// onecat-loc-exempt: cohesive Hy4.1-flash DFly2.1 drafter state machine, target verify and MTP sync
impl super::Hy41FlashRank {
    /// Runs the DFly draft block for every sequence in `round` and returns the sampled top-level
    /// draft token ids `[num_seqs * k]` (identical on all ranks after the optional TP broadcast).
    fn dfly_draft_forward(
        &self,
        sess: &Session,
        comm: Option<&onecat_ops::Comm>,
        round: &crate::MtpRoundInput,
        k: usize,
        anchor: i32,
        rope_delta: i32,
        bonus: i32,
        slots: &[i32],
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
            DevicePtr::from_buf(&b.h_prev),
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
        if !dense && d.host.topk_prev_layers != 0x1f {
            bail!(
                "DFly reuse indices unavailable for anchor {anchor} > {DFLY_DENSE_LIMIT} \
                 (top-k snapshot layers captured={:#x}, expected 0x1f)",
                d.host.topk_prev_layers
            );
        }
        let rows_mod = k.min(3);
        let mut blocks_u16 = vec![0u16; rows_mod * h];
        let mut fused_u16 = vec![0u16; h];
        let mut topk_host = vec![0i32; if dense { 0 } else { DFLY_LAYERS * HY41_INDEX_MAX_SEL }];
        memcpy_d2h_slice_async(&mut blocks_u16, DevicePtr::from_buf(&b.blocks), stream)?;
        memcpy_d2h_slice_async(&mut fused_u16, DevicePtr::from_buf(&b.fuse_out), stream)?;
        if !dense {
            memcpy_d2h_slice_async(&mut topk_host, DevicePtr::from_buf(&b.topk_prev), stream)?;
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
        let bt_ptr = DevicePtr::from_buf(&self.bufs.d_block_table_padded);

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
        let _ = round;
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
                "DFly supports max batch {DFLY_MAX_BATCH} (got {actual_b}); run with --max-concurrency 1"
            );
        }
        // 1D M-RoPE position delta for VLM decode after an image prompt: `rope_pos =
        // logical + delta` (see MtpRoundInput docs). Empty / zero for plain text. The draft
        // block and verify rows both need logical positions (masks / causal selection) and
        // offset rope positions, plus the prefill-staged MRoPE pooled-key table.
        let rope_delta = round.rope_pos_deltas.first().copied().unwrap_or(0);
        let k = round.mtp_steps.max(0) as usize;
        if k == 0 || k > d.dims.steps || k > DFLY_MAX_STEPS {
            bail!(
                "DFly draft width k={k} out of 1..={}",
                d.dims.steps.min(DFLY_MAX_STEPS)
            );
        }
        let num_verify = k + 1;
        let anchor = round.base_kv_lens[0];
        let bonus = round.last_accepted_tokens[0];
        if anchor < 0 {
            bail!("DFly anchor {anchor} is negative");
        }
        if anchor + rope_delta < 0 {
            bail!(
                "DFly verify rope positions would be negative (anchor={anchor}, delta={rope_delta})"
            );
        }
        if rope_delta != 0 && (!self.mrope_pool_active || self.mrope_pool_table.is_none()) {
            bail!(
                "DFly VLM verify requires a prefill-staged MRoPE pool table (delta={rope_delta}); \
                 cannot run a multimodal verify round without a prior vision prefill chunk"
            );
        }
        let src_stride = round.max_blocks_per_seq.max(1) as usize;
        let dst_stride = self.bufs.max_blocks_per_seq;
        if round.verify_slot_mapping.len() < num_verify {
            bail!("DFly round verify_slot_mapping too short");
        }
        let slots: Vec<i32> = round.verify_slot_mapping[..num_verify].to_vec();
        if round.block_table.len() < src_stride {
            bail!("DFly round block_table too short");
        }
        // Padded block table (runner stride) for draft gathers + verify forward metadata.
        let mut padded_bt = vec![-1i32; dst_stride];
        let copy = src_stride.min(dst_stride);
        padded_bt[..copy].copy_from_slice(&round.block_table[..copy]);
        self.bufs
            .d_block_table_padded
            .copy_from_host_slice(&padded_bt, stream)?;

        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.mark_start(sess, stream)?;
        }
        // 1. Draft block + logit correction -> draft tokens.
        let drafts = self
            .dfly_draft_forward(sess, comm, round, k, anchor, rope_delta, bonus, &slots, stream)?;
        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.mark_after_draft(stream)?;
        }

        // 2. Target verify forward on `[bonus, draft_0 .. draft_{k-1}]` at anchor..anchor+k.
        let mut ver_tokens = Vec::with_capacity(num_verify);
        ver_tokens.push(bonus);
        ver_tokens.extend_from_slice(&drafts[..k]);
        // Verify rows: logical positions drive masks / DSA selection; `ver_positions` are the
        // 1D M-RoPE physical rope positions (`anchor + delta + i`, equal to logical for text).
        let (ver_logical, ver_positions) =
            super::dfly::dfly_position_vectors(anchor, rope_delta, num_verify);
        let state_slots: Vec<i32> = round.state_slots.get(..1).map(|s| s.to_vec()).unwrap_or_else(|| vec![-1]);
        let engram_slot = state_slots.first().copied().unwrap_or(-1);
        let pre_engram = if engram_slot >= 0 && (engram_slot as usize) < self.engram_hist.len() {
            self.engram_hist[engram_slot as usize]
        } else {
            [-1i32; 3]
        };
        let pre_indexer = self.indexer_state;
        {
            let d = self.dfly.as_mut().ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
            d.host.verify_pending = Some(VerifyPending {
                k,
                num_verify,
                bonus,
                pre_indexer,
                engram_slot,
                out_slots: round
                    .out_state_slots
                    .get(..num_verify)
                    .map(|s| s.to_vec())
                    .unwrap_or_default(),
                pre_engram,
                pool_delta: rope_delta,
                topk_layers_captured: 0,
                ik_layers_captured: 0,
                pre_tail_layers_captured: 0,
            });
        }
        let step = crate::StepInput {
            token_ids: ver_tokens.clone(),
            positions: ver_positions.clone(),
            slot_mapping: slots.clone(),
            block_table: padded_bt.clone(),
            max_blocks_per_seq: dst_stride as i32,
            seq_lens: vec![anchor + num_verify as i32],
            query_start_loc: vec![0, num_verify as i32],
            state_slots: state_slots.clone(),
            reset_state_slots: Vec::new(),
            logit_token_indices: (0..num_verify as i32).collect(),
            num_seqs: 1,
            num_tokens: num_verify as i32,
            max_q_len: num_verify as i32,
            max_kv_len: anchor + num_verify as i32,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: round.mtp_seq_slots.get(..1).map(|s| s.to_vec()).unwrap_or_default(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: vec![[-1i32; 3]],
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        };
        self.bufs.step_io.validate_step(&step)?;
        // Upload verify step metadata (uses the copy stream + events internally). `upload_step`
        // uploads `positions` (physical rope positions) into `d_positions`; the DSA IndexPool
        // selector reads logical positions from `d_logical_positions`, which `prepare_step`
        // normally fills but the MTP round bypasses, so upload them explicitly here.
        self.bufs.step_io.upload_step(&step, |s| s, stream)?;
        self.bufs
            .d_logical_positions
            .copy_from_host_slice(&ver_logical, stream)?;
        self.step_meta = super::buffers::StepMeta {
            num_seqs: 1,
            num_tokens: num_verify,
            max_blocks_per_seq: dst_stride,
            token_ids: ver_tokens.clone(),
            positions: ver_positions.clone(),
            seq_lens: vec![anchor + num_verify as i32],
            query_start_loc: vec![0, num_verify as i32],
            block_table: padded_bt,
            state_slots,
            engram_prefix_seeds: vec![[-1i32; 3]],
            // Verify rows carry logical positions for masks/Engram/DSA causal selection and
            // physical (`logical + delta`) 1D-RoPE positions for query/k_pe rope. Image tokens
            // live in the already-prefilled prompt, so generated verify rows have no vision
            // inputs and use the scalar tail-64 rope with `pool_delta` for pooled keys.
            logical_positions: ver_logical.clone(),
            vision_inputs: Vec::new(),
            mrope_rope_stride: 0,
            pool_delta: rope_delta,
        };
        let logit_rows: Vec<i32> = (0..num_verify as i32).collect();
        self.forward_impl(sess, comm, Some(&logit_rows), stream)?;
        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.mark_after_verify(stream)?;
        }

        // 3. Rank 0 reads target greedy argmax for all verify rows.
        let mut verify_host = Vec::new();
        if self.rank == 0 {
            {
                let d = self.dfly.as_ref().ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
                argmax_fp16(
                    DevicePtr::from_buf(&self.bufs.d_logits),
                    DeviceMutPtr::from_buf(&d.bufs.verify_ids),
                    num_verify as i32,
                    HY41_VOCAB as i32,
                    false,
                    stream,
                )?;
                let mut v = vec![0i32; num_verify];
                d.bufs.verify_ids.copy_to_host_slice(&mut v, stream)?;
                stream_sync(stream)?;
                verify_host = v;
            }
        }
        if self.rank == 0 {
            Ok((drafts, verify_host))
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
        if b == 0 {
            return Ok(());
        }
        let j = sync
            .accept_indices
            .first()
            .copied()
            .unwrap_or(0)
            .clamp(0, k as i32) as usize;
        let accepted = j + 1;
        let sync_slot = sync.mtp_seq_slots.first().copied().unwrap_or(-1);
        let h_row_bytes = HY41_HIDDEN * 2;
        let idx_row_bytes = HY41_INDEX_MAX_SEL * 4;

        {
            let d = self.dfly.as_mut().ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
            // Save target hidden + top-k snapshot at the last accepted row (row j) for next round.
            if sync_slot >= 0 {
                if sync_slot as usize >= DFLY_MAX_BATCH {
                    bail!("DFly mtp_seq_slot {sync_slot} >= max batch {DFLY_MAX_BATCH}");
                }
                let h_src_off = j * h_row_bytes;
                let h_dst_off = (sync_slot as usize) * h_row_bytes;
                let h_src = DevicePtr::from_buf_offset(&d.bufs.h_rows, h_src_off);
                let h_dst = DeviceMutPtr::from_buf_offset(&d.bufs.h_prev, h_dst_off);
                memcpy_d2d_async(h_dst, h_src, h_row_bytes, stream)?;
                if pending.topk_layers_captured == 0x1f {
                    for layer in 0..DFLY_LAYERS {
                        let src = DevicePtr::from_buf_offset(
                            &d.bufs.topk_rows,
                            (layer * DFLY_MAX_VERIFY + j) * idx_row_bytes,
                        );
                        let dst = DeviceMutPtr::from_buf_offset(
                            &d.bufs.topk_prev,
                            layer * idx_row_bytes,
                        );
                        memcpy_d2d_async(dst, src, idx_row_bytes, stream)?;
                    }
                    d.host.topk_prev_layers = 0x1f;
                } else {
                    d.host.topk_prev_layers = 0;
                }
            }
        }

        // Engram rolling 3-token history: replay the tokens whose KV positions were actually
        // committed (verify input rows 0..=j = `[bonus]` followed by accepted drafts
        // `sync_tokens[0..j]`; `verify[j]` is not in KV yet) and store the result in the
        // committed output state slot (`out_state_slots[j]`), which is the slot the engine
        // assigns to the sequence for the next round (state slots rotate every MTP round).
        let eng_slot = pending
            .out_slots
            .get(j)
            .copied()
            .filter(|&s| s >= 0)
            .unwrap_or(pending.engram_slot);
        if eng_slot >= 0 && (eng_slot as usize) < self.engram_hist.len() {
            let mut hist = pending.pre_engram;
            hist = [hist[1], hist[2], pending.bonus];
            for t in 0..j {
                if let Some(&tok) = sync.sync_tokens.get(t) {
                    hist = [hist[1], hist[2], tok];
                }
            }
            self.engram_hist[eng_slot as usize] = hist;
        }

        // IndexPool rollback: rebuild the persistent pool/tail state for the accepted prefix.
        if let Some(pre) = pending.pre_indexer
            && accepted < num_verify
        {
            self.dfly_rebuild_indexer_state(pre, accepted, &pending, stream)?;
        } else if let Some(pre) = pending.pre_indexer
            && accepted == num_verify
        {
            // The verify forward advanced all DSA layers by exactly num_verify == accepted tokens;
            // keep that committed state (invariant check against the pre-state).
            if let Some(st) = self.indexer_state
                && st.next_pos != pre.next_pos + accepted
            {
                bail!(
                    "DFly verify IndexPool state mismatch: next_pos={} expected {}",
                    st.next_pos,
                    pre.next_pos + accepted
                );
            }
        }
        Ok(())
    }

    /// Rebuilds every DSA layer's pooled keys + tail rows for `accepted` tokens using the pre-tail
    /// snapshot and per-token `ik` rows saved during the verify forward.
    fn dfly_rebuild_indexer_state(
        &mut self,
        pre: super::types::IndexerState,
        accepted: usize,
        pending: &VerifyPending,
        stream: OnecatStream,
    ) -> Result<()> {
        if pending.ik_layers_captured != 0x0fff || pending.pre_tail_layers_captured != 0x0fff {
            bail!(
                "DFly IndexPool rollback requires all 12 DSA layers (ik={:#x} pre_tail={:#x})",
                pending.ik_layers_captured,
                pending.pre_tail_layers_captured
            );
        }
        let d = self.dfly.as_ref().ok_or_else(|| anyhow::anyhow!("DFly state missing"))?;
        let ib = self
            .bufs
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFly rollback requires IndexPool buffers"))?;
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
            // ext = pre_tail[slot][0..tail_count] ++ ik_rows[slot][0..accepted]
            if tail_count > 0 {
                let src = DevicePtr::from_buf_offset(
                    &d.bufs.pre_tail,
                    slot * HY41_INDEX_KPOOL * row_bytes,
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
                slot * DFLY_MAX_VERIFY * row_bytes,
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
                let pooled_off = (slot * ib.max_pools + pre.n_pools) * hd * 2;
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
                // VLM rollback: pooled keys written by the rolled-back group range must be
                // re-roped with the same 3D-MRoPE/delta convention as the verify forward.
                if self.mrope_pool_active {
                    if let Some(ref tab) = self.mrope_pool_table {
                        onecat_ops::vision::hy41_indexer_pool_mrope_fix_fp16(
                            DeviceMutPtr::from_buf_offset(&ib.d_idx_pooled, pooled_off),
                            DevicePtr::from_buf(&self.bufs.rope_cache_dsa),
                            DevicePtr::from_buf(tab),
                            self.mrope_pool_tab_len as i32,
                            self.mrope_pool_tab_len as i32,
                            pending.pool_delta,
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
                let dst_off = slot * HY41_INDEX_KPOOL * row_bytes;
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
        self.indexer_state = Some(super::types::IndexerState {
            n_pools: pre.n_pools + groups,
            tail_count: rem,
            next_pos: pre.next_pos + accepted,
        });
        Ok(())
    }

    /// Saves the per-sequence draft state (last prefill token's target hidden + top-k snapshot)
    /// after a target prefill chunk finishes. Called from `ModelRunner::mtp_prefill_sync`.
    pub(super) fn dfly_prefill_sync(
        &mut self,
        input: &crate::StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(d) = self.dfly.as_mut() else {
            return Ok(());
        };
        let num_seqs = input.num_seqs.max(0) as usize;
        let produces = &input.mtp_produces_output;
        let slots = &input.mtp_seq_slots;
        if produces.is_empty() {
            return Ok(());
        }
        let captured_rows = d.host.capture_rows.clone();
        let topk_last = d.host.topk_layers_last;
        let h_row_bytes = HY41_HIDDEN * 2;
        let idx_row_bytes = HY41_INDEX_MAX_SEL * 4;
        for s in 0..num_seqs {
            if !produces.get(s).copied().unwrap_or(false) {
                continue;
            }
            let slot = slots.get(s).copied().unwrap_or(-1);
            if slot < 0 {
                continue;
            }
            if slot as usize >= DFLY_MAX_BATCH {
                bail!("DFly mtp_seq_slot {slot} >= max batch {DFLY_MAX_BATCH}");
            }
            if captured_rows.len() != num_seqs {
                bail!(
                    "DFly prefill_sync capture rows {} != num_seqs {num_seqs}",
                    captured_rows.len()
                );
            }
            let cap_idx = s;
            let h_src = DevicePtr::from_buf_offset(&d.bufs.h_rows, cap_idx * h_row_bytes);
            let h_dst = DeviceMutPtr::from_buf_offset(&d.bufs.h_prev, slot as usize * h_row_bytes);
            memcpy_d2d_async(h_dst, h_src, h_row_bytes, stream)?;
            if topk_last == 0x1f {
                for layer in 0..DFLY_LAYERS {
                    let src = DevicePtr::from_buf_offset(
                        &d.bufs.topk_rows,
                        (layer * DFLY_MAX_VERIFY + cap_idx) * idx_row_bytes,
                    );
                    let dst = DeviceMutPtr::from_buf_offset(
                        &d.bufs.topk_prev,
                        layer * idx_row_bytes,
                    );
                    memcpy_d2d_async(dst, src, idx_row_bytes, stream)?;
                }
                d.host.topk_prev_layers = 0x1f;
            } else {
                d.host.topk_prev_layers = 0;
            }
        }
        Ok(())
    }
}

