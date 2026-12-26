// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1 prefill chunk sizing against persistent attention/indexer scratch.
//!
//! DSA prefill attention streams key segments of at most `HY41_ATTN_SEG_KEYS`, so the
//! attention gather/expand buffers are bounded. The indexer score/tmp buffers still
//! scale as `2 * prefill_chunk * max_pools * 4` bytes; cap the chunk so those stay
//! within a fixed scratch budget at 512K/1M context while keeping 4096/8192 at 100K.

/// Must match `onecat_models::hy41_flash::types::HY41_ATTN_SEG_KEYS` (plan crate is
/// below models in the dependency DAG; both are asserted by unit tests).
pub const HY41_ATTN_SEG_KEYS: usize = 65_536;
/// Budget for the two indexer score matrices (`d_idx_scores` + `d_idx_tmp`).
pub const HY41_INDEX_SCORE_SCRATCH_BYTES: u64 = 2_684_354_560; // 2.5 GiB

/// Returns the largest supported prefill chunk `<= requested` whose indexer score
/// scratch fits the budget. Non-HostKV paths keep the engine's historical choice.
pub fn hy41_prefill_chunk(requested: usize, max_context: usize, host_kv_active: bool) -> usize {
    let requested = requested.max(1);
    if !host_kv_active {
        return requested;
    }
    let pools = max_context.div_ceil(4).saturating_add(2) as u64;
    let mut out = 512usize.min(requested.max(512));
    for chunk in [512usize, 1024, 2048, 4096, 8192] {
        if chunk > requested {
            continue;
        }
        let bytes = 2u64
            .saturating_mul(chunk as u64)
            .saturating_mul(pools)
            .saturating_mul(4);
        if bytes <= HY41_INDEX_SCORE_SCRATCH_BYTES {
            out = out.max(chunk);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_caps_follow_indexer_score_budget() {
        assert_eq!(hy41_prefill_chunk(4096, 102_400, true), 4096);
        assert_eq!(hy41_prefill_chunk(8192, 102_400, true), 8192);
        assert_eq!(hy41_prefill_chunk(4096, 524_288, true), 2048);
        assert_eq!(hy41_prefill_chunk(4096, 1_048_576, true), 1024);
        assert_eq!(hy41_prefill_chunk(8192, 1_048_576, true), 1024);
        assert_eq!(hy41_prefill_chunk(4096, 1_048_576, false), 4096);
        assert_eq!(hy41_prefill_chunk(256, 102_400, true), 512);
    }
}
