// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — PagedKvPool restore path for persistent SSD L3 prefix entries.
//
// Restores a block chain from the disk tier: leading blocks already resident in the L1 radix
// tree are reused, the remaining blocks are allocated as L1 blocks and inserted into
// `UnifiedRadixCache` under their canonical token-chain hashes, and the caller receives the
// `(logical_block, physical_l1_block)` pairs the rank workers must fill from `kv.r{rank}.bin`.

use anyhow::{Result, bail};

use crate::block_pool::{PagedKvPool, PrefixMatch, SequenceKvState};
use crate::unified_radix::root_prefix_seed;

impl PagedKvPool {
    /// Registers a sequence whose prefix of `max_prefix_blocks` blocks is restored from the
    /// persistent L3 disk tier. Atomic: either the full prefix is installed (sequence registered
    /// with `cached_tokens = max_prefix_blocks * block_size`) or an error is returned with all
    /// allocations/refcounts/locks rolled back and no sequence registered.
    ///
    /// Returns the prefix match plus `(logical_block, physical_l1_block)` pairs for blocks that
    /// are new (not already resident in L1) and therefore need a disk→GPU load before forward.
    pub fn register_sequence_with_l3_prefix_for_lora(
        &mut self,
        seq_id: u64,
        keys: &[u64],
        total_tokens: usize,
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
    ) -> Result<(PrefixMatch, Vec<(u32, i32)>)> {
        if self.seqs.contains_key(&seq_id) {
            bail!("sequence {seq_id} is already registered in PagedKvPool");
        }
        let bs = self.block_size;
        let max_match = max_prefix_blocks
            .min(keys.len())
            .min(total_tokens.saturating_sub(1) / bs.max(1));
        if !self.enable_prefix_cache || bs == 0 || max_match == 0 {
            bail!("L3 restore requires prefix cache and at least one block (max_match={max_match})");
        }

        // 1. Reuse (and pin) the contiguous resident L1 radix prefix; its KV is already valid.
        let m = self.radix.match_and_pin(&keys[..max_match], max_match);
        let l1_matched = m.blocks.len();
        let mut block_table = m.blocks.clone();
        for &phys_id in &m.blocks {
            self.inc_block_ref(phys_id);
        }
        let mut radix_leaf = m.last_node;
        let mut last_block_hash = m.last_hash.unwrap_or_else(|| root_prefix_seed(lora_adapter_hash));

        // 2. Allocate the remaining blocks, leaving at least one free block for the tail token.
        let need = max_match - l1_matched;
        let mut restored_keys = Vec::with_capacity(need);
        let mut restored_blocks = Vec::with_capacity(need);
        let mut load_blocks: Vec<(u32, i32)> = Vec::with_capacity(need);
        let mut failure: Option<&'static str> = None;
        for (i, &key_hash) in keys.iter().enumerate().take(max_match).skip(l1_matched) {
            if self.free_blocks() <= 1 {
                failure = Some("no free L1 block (pool pinned)");
                break;
            }
            let logical = block_table.len();
            let phys = if self.dcp_size > 1 {
                match self.alloc_block_for_dcp_shard(i % self.dcp_size) {
                    Some(id) => id as i32,
                    None => {
                        failure = Some("no free block on DCP shard");
                        break;
                    }
                }
            } else {
                match self.alloc_block_for_logical(logical) {
                    Ok(id) => id,
                    Err(_) => {
                        failure = Some("block allocation failed");
                        break;
                    }
                }
            };
            restored_keys.push(key_hash);
            restored_blocks.push(phys);
            load_blocks.push((logical as u32, phys));
            block_table.push(phys);
        }

        if failure.is_some() || restored_keys.len() != need {
            // Roll back before touching the radix tree / sequence table.
            for phys in restored_blocks {
                self.release_block(phys);
            }
            for phys in &m.blocks {
                self.release_block(*phys);
            }
            if let Some(leaf) = m.last_node {
                self.radix.dec_lock_ref(leaf);
            }
            bail!(
                "L3 restore could not allocate {} blocks: {}",
                need,
                failure.unwrap_or("allocation stopped early")
            );
        }

        // 3. Publish the new blocks in the radix tree under the canonical token-chain hashes.
        if !restored_keys.is_empty() {
            let (end_node, adopted) = self.radix.insert_from(
                radix_leaf,
                &restored_keys,
                &restored_blocks,
                true,
            );
            for (&phys_id, &was_adopted) in restored_blocks.iter().zip(adopted.iter()) {
                if was_adopted {
                    self.blocks[phys_id as usize].in_radix = true;
                }
            }
            radix_leaf = end_node;
            if let Some(&last_h) = restored_keys.last() {
                last_block_hash = last_h;
            }
        }

        let cached_tokens = max_match * bs;
        self.seqs.insert(
            seq_id,
            SequenceKvState {
                block_table,
                committed_len: cached_tokens,
                hashed_blocks: max_match,
                last_block_hash,
                radix_leaf,
                lora_adapter_hash,
            },
        );
        self.prefix_hits += max_match as u64;
        self.prefix_lookups += max_match as u64;
        Ok((
            PrefixMatch {
                cached_tokens,
                cached_blocks: max_match,
            },
            load_blocks,
        ))
    }
}
