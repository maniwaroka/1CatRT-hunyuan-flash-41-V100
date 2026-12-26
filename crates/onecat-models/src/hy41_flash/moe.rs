// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash MLP sublayer: dense layer-0 MLP and LatentMoE (1..41).

use anyhow::{Result, bail};
use onecat_ops::moe::{moe_nvfp4_grouped_forward, moe_router_topk};
use onecat_ops::norm_hc::{add_fp16, silu_and_mul_fp16};
use onecat_ops::tensor::tensor_slice_copy_fp16;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatMoeActivation, OnecatMoeNvfp4GroupedDesc, OnecatMoeRouterDesc,
    OnecatSliceCopyDesc, OnecatStream, Session,
};

use super::Hy41FlashRank;
use super::types::{HY41_HIDDEN, HY41_LATENT, HY41_NUM_EXPERTS, HY41_TOP_K};
use super::weights::Hy41MlpWeights;

impl Hy41FlashRank {
    /// Runs the post-attention norm + MLP/MoE sublayer + `hc_post` for layer `il`.
    pub(super) fn mlp_sublayer(
        &mut self,
        sess: &Session,
        comm: Option<&onecat_ops::Comm>,
        il: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let hidden = HY41_HIDDEN as i32;
        let ws = self.bufs.d_workspace_mut();
        let ws_bytes = self.bufs.d_workspace.len();
        // post_attention_layernorm(cur) -> d_hidden
        {
            let norm = self.weights.layers[il].post_attention_layernorm;
            self.rms_norm(
                DevicePtr::from_buf(&self.bufs.d_cur),
                norm,
                DeviceMutPtr::from_buf(&self.bufs.d_hidden),
                num_tokens,
                hidden,
                stream,
            )?;
        }
        let d_normed = DevicePtr::from_buf(&self.bufs.d_hidden);

        let is_moe = matches!(self.weights.layers[il].mlp, Hy41MlpWeights::LatentMoe { .. });
        if !is_moe {
            // ---------------- Dense MLP (layer 0) ----------------
            let Hy41MlpWeights::Dense {
                gate_proj,
                up_proj,
                down_proj,
                post_fc2_norm,
            } = self.weights.layers[il].mlp
            else {
                unreachable!()
            };
            let inter_local = self.dims.dense_inter_local as i32; // 3456
            gate_proj.forward(
                sess,
                d_normed,
                DeviceMutPtr::from_buf(&self.bufs.d_dense_h),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            up_proj.forward(
                sess,
                d_normed,
                DeviceMutPtr::from_buf(&self.bufs.d_dense_up),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            // gate_up [T, 2*I]: gate at [0..I], up at [I..2I] (both copied with stride 2*I).
            for (src, col_off) in [
                (self.bufs.d_dense_h.as_ptr(), 0i32),
                (self.bufs.d_dense_up.as_ptr(), inter_local),
            ] {
                tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src,
                        dst: self.bufs.d_dense_gate_up.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: inter_local,
                        src_stride: inter_local,
                        src_col_off: 0,
                        dst_stride: 2 * inter_local,
                        dst_col_off: col_off,
                    },
                    stream,
                )?;
            }
            // SiLU(gate)*up -> d_dense_h [T, I] (no clamp for dense MLP). Reuse the up
            // scratch buffer: it was already copied into d_dense_gate_up and is sized for
            // dense_inter_local (d_sub_out is only hidden-wide).
            silu_and_mul_fp16(
                DevicePtr::from_buf(&self.bufs.d_dense_gate_up),
                DeviceMutPtr::from_buf(&self.bufs.d_dense_h),
                num_tokens,
                inter_local,
                0.0,
                stream,
            )?;
            // Dense down-projection partial -> `d_sub_out`; the all-reduce + post_fc2 RMSNorm
            // helper fuses both in place on `d_sub_out` for eligible prefill steps.
            down_proj.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_dense_h),
                DeviceMutPtr::from_buf(&self.bufs.d_sub_out),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            self.all_reduce_rms_norm_sub_out(comm, post_fc2_norm, num_tokens, hidden, stream)?;
        } else {
            // ---------------- LatentMoE (layers 1..41) ----------------
            let Hy41MlpWeights::LatentMoe {
                router,
                e_score_bias,
                routed_down,
                routed_up,
                shared_gate,
                shared_up,
                shared_down,
                combine_norm,
                ref experts,
            } = self.weights.layers[il].mlp
            else {
                unreachable!()
            };
            let experts = *experts;
            let inter_local = self.dims.inter_local as i32; // 384

            // Router: logits = cur_fp16 @ gate.weight^T (FP32 out), sigmoid + bias top-16.
            router.forward_fp32(
                sess,
                d_normed,
                DeviceMutPtr::from_buf(&self.bufs.d_router_logits),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            moe_router_topk(
                &OnecatMoeRouterDesc {
                    logits: self.bufs.d_router_logits.as_ptr(),
                    e_score_bias: e_score_bias.as_ptr(),
                    out_expert_ids: DeviceMutPtr::from_buf(&self.bufs.d_expert_ids)
                        .as_typed_mut_ptr::<i32>(),
                    out_expert_weights: DeviceMutPtr::from_buf(&self.bufs.d_expert_weights)
                        .as_typed_mut_ptr::<f32>(),
                    num_tokens,
                    num_experts: HY41_NUM_EXPERTS as i32,
                    top_k: HY41_TOP_K as i32,
                    scoring_func: 1,
                    norm_topk_prob: true,
                    routed_scaling_factor: self.dims.routed_scale,
                    logits_fp32: true,
                },
                stream,
            )?;

            // z = cur @ routed_expert_down_proj^T -> [T, 1536]
            routed_down.forward(
                sess,
                d_normed,
                DeviceMutPtr::from_buf(&self.bufs.d_z),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            // Local NVFP4 experts (H=1536 in, I_local=384, E=512, top16, swiglu_limit=10).
            let ws_bytes_raw = self.bufs.d_workspace.len();
            if (num_tokens as usize) * HY41_TOP_K * (self.dims.inter_local) * 2 + 4096 > ws_bytes_raw {
                bail!(
                    "Hy4.1 M1: MoE workspace too small for {num_tokens} tokens ({ws_bytes_raw} B)"
                );
            }
            moe_nvfp4_grouped_forward(
                sess,
                &OnecatMoeNvfp4GroupedDesc {
                    hidden_states: self.bufs.d_z.as_ptr(),
                    w13_codes: experts.w13_codes.as_ptr(),
                    w13_scales: experts.w13_scales.as_ptr(),
                    w13_gscales: experts.w13_gscales.as_typed_ptr::<f32>(),
                    w13_global_scale_host: experts.w13_global_scale_host,
                    w13_up_gscales: experts.w13_up_gscales.as_typed_ptr::<f32>(),
                    w13_up_global_scale_host: experts.w13_up_global_scale_host,
                    w2_codes: experts.w2_codes.as_ptr(),
                    w2_scales: experts.w2_scales.as_ptr(),
                    w2_gscales: experts.w2_gscales.as_typed_ptr::<f32>(),
                    w2_global_scale_host: experts.w2_global_scale_host,
                    expert_ids: DevicePtr::from_buf(&self.bufs.d_expert_ids).as_typed_ptr::<i32>(),
                    expert_weights: DevicePtr::from_buf(&self.bufs.d_expert_weights)
                        .as_typed_ptr::<f32>(),
                    shared_out: std::ptr::null(),
                    shared_gate_logits: std::ptr::null(),
                    output: self.bufs.d_y_partial.as_mut_ptr(),
                    workspace: self.bufs.d_workspace.as_mut_ptr(),
                    workspace_bytes: ws_bytes_raw,
                    num_tokens,
                    num_experts: HY41_NUM_EXPERTS as i32,
                    top_k: HY41_TOP_K as i32,
                    hidden_size: HY41_LATENT as i32,
                    intermediate_size: inter_local,
                    swiglu_limit: self.dims.swiglu_limit,
                    layout: experts.layout,
                    vec4_interleaved: false,
                    per_expert_scale: std::ptr::null(),
                    activation: OnecatMoeActivation::ONECAT_MOE_ACT_SWIGLU,
                },
                stream,
            )?;
            // routed_up_proj is replicated: apply to the per-rank partial latent sum; linearity
            // lets the final all-reduce complete both routed and shared contributions together.
            routed_up.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_y_partial),
                DeviceMutPtr::from_buf(&self.bufs.d_routed_up),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            // Shared expert (unclamped) sharded column-parallel (gate/up) + row-parallel (down).
            shared_gate.forward(
                sess,
                d_normed,
                DeviceMutPtr::from_buf(&self.bufs.d_shared_gate),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            shared_up.forward(
                sess,
                d_normed,
                DeviceMutPtr::from_buf(&self.bufs.d_shared_h),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            for (src, col_off) in [
                (self.bufs.d_shared_gate.as_ptr(), 0i32),
                (self.bufs.d_shared_h.as_ptr(), inter_local),
            ] {
                tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src,
                        dst: self.bufs.d_shared_gate_up.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: inter_local,
                        src_stride: inter_local,
                        src_col_off: 0,
                        dst_stride: 2 * inter_local,
                        dst_col_off: col_off,
                    },
                    stream,
                )?;
            }
            silu_and_mul_fp16(
                DevicePtr::from_buf(&self.bufs.d_shared_gate_up),
                DeviceMutPtr::from_buf(&self.bufs.d_shared_h),
                num_tokens,
                inter_local,
                0.0,
                stream,
            )?;
            shared_down.forward(
                sess,
                DevicePtr::from_buf(&self.bufs.d_shared_h),
                DeviceMutPtr::from_buf(&self.bufs.d_shared_down),
                num_tokens,
                ws,
                ws_bytes,
                stream,
            )?;
            // Routed + shared partial sum -> `d_sub_out`; the all-reduce + combine RMSNorm
            // helper fuses both in place on `d_sub_out` for eligible prefill steps.
            add_fp16(
                DevicePtr::from_buf(&self.bufs.d_routed_up),
                DevicePtr::from_buf(&self.bufs.d_shared_down),
                DeviceMutPtr::from_buf(&self.bufs.d_sub_out),
                i64::from(num_tokens) * i64::from(hidden),
                stream,
            )?;
            self.all_reduce_rms_norm_sub_out(comm, combine_norm, num_tokens, hidden, stream)?;
        }
        Ok(())
    }
}
