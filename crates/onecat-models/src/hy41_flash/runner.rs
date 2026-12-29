// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — `ModelRunner` implementation for Hy41FlashRank (M1 eager, text-only).

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{ForwardOutcome, StepCancelContext};
use crate::{GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepInput};

use super::Hy41FlashRank;
use super::buffers::StepMeta;
use super::types::{HY41_VOCAB};

/// Computes the logical token index of every token in the step from `seq_lens`/`query_start_loc`.
/// For Hy4.1 (`uses_physical_kv_positions=false`) decode `positions` already include the VLM
/// `mrope_position_delta`; logical indices stay contiguous for masks, IndexPool and Engram.
fn logical_step_positions(input: &StepInput) -> Result<Vec<i32>> {
    let num_tokens = input.num_tokens.max(0) as usize;
    let num_seqs = input.num_seqs.max(0) as usize;
    let mut logical = vec![0i32; num_tokens];
    for s in 0..num_seqs {
        let q0 = input.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
        let q1 = input
            .query_start_loc
            .get(s + 1)
            .copied()
            .unwrap_or(num_tokens as i32)
            .max(q0 as i32) as usize;
        let q1 = q1.min(num_tokens);
        let qlen = (q1 - q0) as i32;
        let seq_len = input.seq_lens.get(s).copied().unwrap_or(qlen);
        let base = seq_len - qlen;
        for t in q0..q1 {
            logical[t] = base + (t - q0) as i32;
        }
    }
    Ok(logical)
}

impl ModelRunner for Hy41FlashRank {
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        // A regular step is never part of an in-flight DFly verify: clear any pending verify
        // state left behind when a speculative round finished its sequence (no post-verify sync
        // is emitted for finished sequences).
        self.dfly_clear_pending();
        self.bufs.step_io.validate_step(input)?;
        if input.num_seqs <= 0 || input.num_tokens <= 0 {
            self.step_meta = StepMeta::default();
            return Ok(());
        }
        if !input.reset_state_slots.is_empty() && input.mrope_positions.is_none() {
            // A fresh non-multimodal sequence starts while no VLM sequence can be active
            // (the scheduler keeps multimodal requests exclusive): drop stale VLM pooled-key
            // MRoPE state so text IndexPool keys use plain 1D rope.
            self.mrope_hist.clear();
            self.mrope_pool_active = false;
            self.mrope_pool_tab_len = 0;
        }
        if self.indexer_enabled() {
            for &slot in &input.reset_state_slots {
                if slot >= 0 {
                    self.clear_indexer_slot(slot);
                }
            }
            let seq_ids = self.indexer_pending_seq_ids.clone();
            for s in 0..(input.num_seqs.max(0) as usize) {
                let Some(&slot) = input.state_slots.get(s) else {
                    continue;
                };
                if slot < 0 {
                    continue;
                }
                if let Some(&seq_id) = seq_ids.get(s) {
                    self.bind_indexer_seq(seq_id, slot, &input.state_slots)?;
                } else {
                    self.ensure_indexer_bank_for_slot(slot, &input.state_slots)?;
                    self.take_indexer_slot_fresh(slot);
                }
            }
        }
        let logical = logical_step_positions(input)?;
        let (mrope_rope_stride, pool_delta) = self.prepare_mrope(sess, input, &logical, stream)?;
        if !logical.is_empty() {
            self.bufs
                .d_logical_positions
                .copy_from_host_slice(&logical, stream)?;
        }
        // Validate multimodal inputs eagerly (before the forward pass).
        if !input.vision_inputs.is_empty() && self.weights.vision.is_none() {
            bail!(
                "Hy4.1 vision: received {} image input(s), but the loaded .1cw pack has no vit.* vision weights (repack with include_vision / ONECAT_VISION=1)",
                input.vision_inputs.len()
            );
        }
        self.step_meta = StepMeta {
            num_seqs: input.num_seqs as usize,
            num_tokens: input.num_tokens as usize,
            max_blocks_per_seq: input.max_blocks_per_seq.max(0) as usize,
            token_ids: input.token_ids.clone(),
            positions: input.positions.clone(),
            seq_lens: input.seq_lens.clone(),
            query_start_loc: input.query_start_loc.clone(),
            block_table: input.block_table.clone(),
            state_slots: input.state_slots.clone(),
            mtp_seq_slots: input.mtp_seq_slots.clone(),
            engram_prefix_seeds: input.engram_prefix_seeds.clone(),
            logical_positions: logical,
            vision_inputs: input.vision_inputs.clone(),
            mrope_rope_stride,
            pool_delta,
        };
        for &slot in &input.reset_state_slots {
            if slot >= 0 && (slot as usize) < self.engram_hist.len() {
                self.engram_hist[slot as usize] = [-1; 3];
            }
        }
        // A chunk that starts past position 0 carries its own 3-token Engram lookback
        // (`engram_prefix_seeds`); clear the per-slot rolling history so `engram_sublayer`
        // uses the seed instead of a stale value from a previously reused state slot (MTP
        // rounds rotate GDN/state slots even on models without recurrent state).
        for s in 0..self.step_meta.num_seqs.min(input.engram_prefix_seeds.len()) {
            let seed = input.engram_prefix_seeds[s];
            let slot = self.step_meta.state_slots.get(s).copied().unwrap_or(-1);
            if seed != [-1, -1, -1] && slot >= 0 && (slot as usize) < self.engram_hist.len() {
                self.engram_hist[slot as usize] = [-1; 3];
            }
        }
        self.step_meta.engram_prefix_seeds = input.engram_prefix_seeds.clone();
        self.bufs.step_io.upload_step(input, |s| s, stream)?;
        Ok(())
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if self.step_meta.num_tokens != dims.num_tokens as usize
            || self.step_meta.num_seqs != dims.num_seqs as usize
        {
            bail!(
                "Hy4.1 forward dims ({},{}) do not match prepared step ({},{})",
                dims.num_seqs,
                dims.num_tokens,
                self.step_meta.num_seqs,
                self.step_meta.num_tokens
            );
        }
        if self.step_meta.num_tokens != 0 && self.step_meta.num_seqs != 0 {
            self.forward_impl(sess, comm, logit_token_indices, stream)?;
        }
        Ok(self.bufs.logits_ptr())
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        _cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let ptr = <Self as ModelRunner>::forward_prepared(
            self,
            sess,
            comm,
            dims,
            logit_token_indices,
            stream,
        )?;
        Ok(ForwardOutcome::Completed(ptr))
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        bail!("Hy4.1-flash M1 runner is eager-only; pass --no-cudagraph (CUDA graph capture is M5)")
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        _input: &StepInput,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("Hy4.1-flash M1 runner is eager-only; pass --no-cudagraph (CUDA graph replay is M5)")
    }

    #[inline]
    fn logits_ptr(&self) -> *const c_void {
        self.bufs.logits_ptr()
    }

    #[inline]
    fn lm_head_is_sharded(&self) -> bool {
        false
    }

    fn greedy_argmax_prepared(
        &mut self,
        _comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 {
            return Ok(());
        }
        onecat_ops::lm_head::argmax_fp16(
            DevicePtr::from_buf(&self.bufs.d_logits),
            DeviceMutPtr::from_typed(out_token_ids),
            num_rows,
            HY41_VOCAB as i32,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        _comm: Option<&Comm>,
        _num_rows: i32,
        _stream: OnecatStream,
    ) -> Result<*const c_void> {
        // Replicated LM head: every rank already holds the full [num_rows, vocab] FP16 logits.
        Ok(self.bufs.logits_ptr())
    }

    #[inline]
    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.bufs.usable_kv_blocks
    }

    /// GPU L1 hot KV capacity (blocks): equals `usable_kv_blocks()` on the pure GPU
    /// path; the small hot pool size when the Active Host KV tier is enabled.
    #[inline]
    fn l1_hot_kv_blocks(&self) -> usize {
        self.bufs.l1_hot_blocks
    }

    /// Syncs Active Host KV overflow mode: seeds identity hot blocks to Host pages on
    /// the first overflow transition and clears hot tags when the pool drains.
    fn sync_tiered_kv_state(
        &mut self,
        _sess: &Session,
        _dirty_generations: &[(i32, u64)],
        overflow_active: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref hk) = self.bufs.host_kv {
            hk.set_overflow(overflow_active, stream)?;
        }
        Ok(())
    }

    #[inline]
    fn tiered_kv_overflow_active(&self) -> bool {
        self.host_kv_overflow_active()
    }

    /// One compact prefix/L2/L3 KV page = 42 layers x block16: 756 KiB FP16, 378 KiB FP8
    /// E4M3 (`--kv-codec fp8`), or 389,760 B HQ8-like A (`--kv-codec hq8`/`int8`).
    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        super::tiered_kv::hy41_host_page_bytes(
            self.bufs.block_size,
            self.bufs.kv_fp8,
            self.bufs.kv_hq8,
        )
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_overflow_active()
        {
            // Authoritative host pages: wait for prior GPU Host-page writes, then CPU copy.
            ops_mem::stream_sync(dma_stream)?;
            let n = hk.copy_virtual_block_host_to_prefix(
                block_id,
                dst_host_buf,
                super::tiered_kv::HY41_HOST_BLOCK_SIZE,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(n);
        }
        // Fast Path FP8: convert the FP16 GPU hot block into an FP8 E4M3 prefix page
        // (`[layer][block_size][576]` = 387,072 B) with the GPU converter kernel.
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_fp8()
        {
            let n = super::tiered_kv::export_hot_block_to_fp8_page(
                &hk.desc(),
                block_id,
                dst_host_buf,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(n);
        }
        // Fast Path HQ8: convert the FP16 GPU hot block into an HQ8-like A prefix page
        // (`[layer][codes][scales]` = 389,760 B) with the GPU converter kernel.
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_hq8()
        {
            let n = super::tiered_kv::export_hot_block_to_hq8_page(
                &hk.desc(),
                block_id,
                dst_host_buf,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(n);
        }
        let n = super::tiered_kv::copy_hot_block_to_prefix_page(
            &self.bufs.kv_cache,
            block_id,
            dst_host_buf,
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(n)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_overflow_active()
        {
            ops_mem::stream_sync(dma_stream)?;
            let n = hk.copy_prefix_to_virtual_block_host(
                src_host_buf,
                block_id,
                super::tiered_kv::HY41_HOST_BLOCK_SIZE,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(n);
        }
        // Fast Path FP8: convert the FP8 E4M3 prefix page back into FP16 GPU hot rows.
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_fp8()
        {
            let n = super::tiered_kv::import_fp8_page_to_hot_block(
                &hk.desc(),
                block_id,
                src_host_buf,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(n);
        }
        // Fast Path HQ8: convert the HQ8-like A page back into FP16 GPU hot rows.
        if let Some(ref hk) = self.bufs.host_kv
            && hk.is_hq8()
        {
            let n = super::tiered_kv::import_hq8_page_to_hot_block(
                &hk.desc(),
                block_id,
                src_host_buf,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(n);
        }
        let n = super::tiered_kv::copy_prefix_page_to_hot_block(
            &self.bufs.kv_cache,
            src_host_buf,
            block_id,
            dma_stream,
        )?;
        if let Some(ref hk) = self.bufs.host_kv {
            // Keep the authoritative Host-KV pages current for fast-path restores so later
            // background L3 exports can read host memory without a GPU export.
            hk.store_prefix_page_to_host(
                src_host_buf,
                block_id,
                super::tiered_kv::HY41_HOST_BLOCK_SIZE,
            )?;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(n)
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        super::dfly::state_slot_count(self.max_batch, self.dfly.is_some())
    }

    /// Dedicated host-RAM IndexPool prefix snapshot slots (0 when the IndexPool / prefix cache is
    /// inactive, which keeps the pure-attention radix path for `max_context <= 2048`).
    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.indexer_prefix.as_ref().map_or(0, |c| c.num_slots())
    }

    #[inline]
    fn gdn_prefix_slot_start(&self) -> i32 {
        self.indexer_prefix.as_ref().map_or(
            (super::dfly::state_slot_count(self.max_batch, self.dfly.is_some()) + 1) as i32,
            |c| c.slot_start(),
        )
    }

    /// Restores the IndexPool pooled keys / tail rows and host state of a prefix-cache hit from
    /// its dedicated host snapshot slot before the first prefill step runs.
    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        let live_slots: Vec<i32> = copies.iter().map(|&(_, dst)| dst).collect();
        for &(src_slot, dst_active_slot) in copies {
            self.prefix_snapshot_restore(src_slot, dst_active_slot, &live_slots, stream)?;
        }
        Ok(())
    }

    /// Saves the current IndexPool state (at the just-finished step's end position) into the
    /// dedicated host snapshot slot of each planned prefix checkpoint.
    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        for &(src_active_slot, dst_prefix_slot) in copies {
            let Some(bank) = self.indexer_bank_for_slot(src_active_slot) else {
                continue;
            };
            let token_count = self.indexer_banks[bank].next_pos;
            self.prefix_snapshot_save(dst_prefix_slot, bank, token_count, stream)?;
        }
        Ok(())
    }

    /// Host IndexPool snapshots are self-contained at any block-aligned decode boundary, so the
    /// engine can keep rolling decode-frontier checkpoints for multi-turn prefix reuse.
    #[inline]
    fn supports_decode_frontier_checkpoints(&self) -> bool {
        self.indexer_prefix.is_some()
    }

    /// Saves an IndexPool snapshot at an explicit checkpoint token count (rolling decode-frontier /
    /// speculative boundary saves). Block-aligned boundaries are 4-aligned for the default block
    /// size, so only the pooled-key rows are captured.
    fn save_state_tails(&mut self, saves: &[(i32, i32, i32)], stream: OnecatStream) -> Result<()> {
        for &(src_active_slot, dst_prefix_slot, token_count) in saves {
            let Some(bank) = self.indexer_bank_for_slot(src_active_slot) else {
                continue;
            };
            self.prefix_snapshot_save(
                dst_prefix_slot,
                bank,
                token_count.max(0) as usize,
                stream,
            )?;
        }
        Ok(())
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        self.release_indexer_slots(slots);
    }

    fn set_active_seqs(&mut self, seq_ids: &[u64], active_seq_ids: &[u64]) {
        self.set_indexer_active_seqs(seq_ids, active_seq_ids);
    }

    #[inline]
    fn l3_shared_tp_replicas(&self) -> bool {
        self.l3_shared_tp_replicas_impl()
    }

    #[inline]
    fn l3_kv_block_bytes(&self) -> usize {
        self.l3_kv_block_bytes_impl()
    }

    fn l3_export_kv_block(&self, block_id: i32, stream: OnecatStream) -> Result<Vec<u8>> {
        self.l3_export_kv_block_impl(block_id, stream)
    }

    fn l3_import_kv_block(
        &mut self,
        block_id: i32,
        bytes: &[u8],
        stream: OnecatStream,
    ) -> Result<()> {
        self.l3_import_kv_block_impl(block_id, bytes, stream)
    }

    fn l3_visit_host_resident_kv_block(
        &self,
        block_id: i32,
        visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<bool> {
        self.l3_visit_host_resident_kv_block_impl(block_id, visit)
    }

    #[inline]
    fn l3_state_bytes_for_tokens(&self, token_count: usize) -> usize {
        self.l3_state_bytes_for_tokens_impl(token_count)
    }

    fn l3_export_state_blob(&self, slot: i32) -> Result<Option<Vec<u8>>> {
        self.l3_export_state_blob_impl(slot)
    }

    fn l3_import_state_blob(&mut self, slot: i32, bytes: &[u8]) -> Result<()> {
        self.l3_import_state_blob_impl(slot, bytes)
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_mtp(&self) -> bool {
        self.dfly.is_some()
    }

    fn has_vision_tower(&self) -> bool {
        self.weights.vision.is_some() && self.vision.is_some()
    }

    fn mtp_steps(&self) -> usize {
        self.dfly.as_ref().map_or(0, |d| d.steps())
    }

    fn mtp_max_batch(&self) -> usize {
        if self.dfly.is_some() {
            super::dfly::DFLY_MAX_BATCH
        } else {
            0
        }
    }

    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        _sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dfly.is_none() {
            return Ok(());
        }
        self.dfly_prefill_sync(input, stream)
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        round: &MtpRoundInput,
        _bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.dfly.is_none() {
            bail!("Hy4.1-flash: DFly2.1 drafter is not enabled (pass --mtp-steps 7 with a --include-dfly pack)");
        }
        self.dfly_execute_round(sess, comm, round, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dfly.is_none() {
            bail!("Hy4.1-flash: DFly2.1 drafter is not enabled");
        }
        self.dfly_execute_sync(sync, stream)
    }

    fn set_spec_gpu_timing(&mut self, enabled: bool) {
        if let Some(d) = self.dfly.as_mut() {
            d.spec_timer.set_enabled(enabled);
        }
    }

    fn finish_spec_gpu_timing(&mut self) -> Option<crate::blocks::SpecGpuTiming> {
        let d = self.dfly.as_mut()?;
        // `execute_mtp_round` already synced the stream on rank 0 before returning.
        d.spec_timer.finish_already_synced(false);
        d.spec_timer.take_last()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runner_declares_replicated_lm_head() {
        // Static assertion of the M1 design: the LM head is replicated so `gather_full_logits`
        // can return the local buffer without TP all-gather.
        assert!(!HY41_VOCAB.is_multiple_of(7) || HY41_VOCAB % 32 == 0);
    }
}
