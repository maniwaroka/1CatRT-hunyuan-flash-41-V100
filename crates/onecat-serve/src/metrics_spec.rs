// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Speculative-decode Prometheus telemetry (RSI-0049 per-tier counters).

use std::fmt::Write;

use onecat_engine::{
    L2StateMetrics, L3PrefixMetrics, SchedulerMetricsSnapshot, SpecTelemetryStats,
};
use serde_json::{Value, json};

/// Builds the `/v1/1cat/status` `prefix_cache.l2_state` JSON payload when Premix L2 state tiering is active.
pub(crate) fn build_prefix_state_l2_status(m: &L2StateMetrics) -> Option<Value> {
    (m.capacity > 0).then(|| {
        json!({
            "capacity": m.capacity,
            "resident": m.used,
            "demotes": m.demotes,
            "zero_copy_demotes": m.zero_copy_demotes,
            "promotes": m.promotes,
            "hits": m.hits,
            "evictions": m.evictions,
        })
    })
}

/// Appends Premix L2 CPU prefix-state tier Prometheus metrics when active.
pub(super) fn append_prefix_state_l2_telemetry(
    out: &mut String,
    escaped: &str,
    m: &L2StateMetrics,
) {
    if m.capacity == 0 {
        return;
    }
    let _ = write!(
        out,
        "# HELP onecat_prefix_state_l2_slots_capacity Bounded L2 CPU warm prefix-state slab capacity per rank.\n\
         # TYPE onecat_prefix_state_l2_slots_capacity gauge\n\
         onecat_prefix_state_l2_slots_capacity{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_slots_resident Currently occupied L2 CPU warm prefix-state slots.\n\
         # TYPE onecat_prefix_state_l2_slots_resident gauge\n\
         onecat_prefix_state_l2_slots_resident{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_demotes_total Cumulative L1-to-L2 state DMA demotions.\n\
         # TYPE onecat_prefix_state_l2_demotes_total counter\n\
         onecat_prefix_state_l2_demotes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_zero_copy_demotes_total Cumulative L1-to-L2 mirror re-demotions avoiding DMA.\n\
         # TYPE onecat_prefix_state_l2_zero_copy_demotes_total counter\n\
         onecat_prefix_state_l2_zero_copy_demotes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_promotes_total Cumulative L2-to-L1 state DMA promotions.\n\
         # TYPE onecat_prefix_state_l2_promotes_total counter\n\
         onecat_prefix_state_l2_promotes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_evictions_total Cumulative L2 CPU warm state evictions.\n\
         # TYPE onecat_prefix_state_l2_evictions_total counter\n\
         onecat_prefix_state_l2_evictions_total{{model=\"{escaped}\"}} {}\n",
        m.capacity, m.used, m.demotes, m.zero_copy_demotes, m.promotes, m.evictions,
    );
}

/// Appends the speculative-decode metric family to the Prometheus exposition: draft token
/// flow, acceptance ratio, mean wall time per verification round, the fixed-width round
/// distribution behind the dynamic-K controller, and the regular-decode baseline for
/// like-for-like comparison (#1891).
pub(super) fn append_spec_telemetry(out: &mut String, escaped: &str, sp: &SpecTelemetryStats) {
    let accept_ratio = if sp.draft_proposed > 0 {
        sp.draft_accepted as f64 / sp.draft_proposed as f64
    } else {
        0.0
    };
    let avg_round_s = if sp.spec_batch_rounds > 0 {
        sp.spec_round_wall_us as f64 / 1e6 / sp.spec_batch_rounds as f64
    } else {
        0.0
    };
    let regular_avg_step_s = if sp.regular_decode_steps > 0 {
        sp.regular_decode_wall_us as f64 / 1e6 / sp.regular_decode_steps as f64
    } else {
        0.0
    };
    let _ = write!(
        out,
        "# HELP onecat_spec_decode_draft_tokens_total Cumulative draft tokens proposed by the drafter.\n\
         # TYPE onecat_spec_decode_draft_tokens_total counter\n\
         onecat_spec_decode_draft_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_draft_accepted_total Cumulative draft tokens accepted by verification.\n\
         # TYPE onecat_spec_decode_draft_accepted_total counter\n\
         onecat_spec_decode_draft_accepted_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_verified_tokens_total Cumulative tokens processed by speculative verification rounds.\n\
         # TYPE onecat_spec_decode_verified_tokens_total counter\n\
         onecat_spec_decode_verified_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_delivered_tokens_total Cumulative target tokens delivered by speculative decoding.\n\
         # TYPE onecat_spec_decode_delivered_tokens_total counter\n\
         onecat_spec_decode_delivered_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_trimmed_tokens_total Cumulative speculative tokens trimmed after acceptance.\n\
         # TYPE onecat_spec_decode_trimmed_tokens_total counter\n\
         onecat_spec_decode_trimmed_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_accept_ratio Accepted draft tokens over proposed draft tokens [0..1].\n\
         # TYPE onecat_spec_decode_accept_ratio gauge\n\
         onecat_spec_decode_accept_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_spec_decode_avg_round_seconds Mean wall time per speculative verification round.\n\
         # TYPE onecat_spec_decode_avg_round_seconds gauge\n\
         onecat_spec_decode_avg_round_seconds{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_spec_decode_rounds_by_k Cumulative speculative verification rounds at draft width k.\n\
         # TYPE onecat_spec_decode_rounds_by_k counter\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"1\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"2\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"3\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"4\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"5\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"6\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"7\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"8\"}} {}\n\
         # HELP onecat_regular_decode_steps_total Cumulative pure regular-decode GPU steps (no speculation).\n\
         # TYPE onecat_regular_decode_steps_total counter\n\
         onecat_regular_decode_steps_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_regular_decode_tokens_total Cumulative tokens emitted by pure regular-decode GPU steps.\n\
         # TYPE onecat_regular_decode_tokens_total counter\n\
         onecat_regular_decode_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_regular_decode_avg_step_seconds Mean wall time per pure regular-decode GPU step.\n\
         # TYPE onecat_regular_decode_avg_step_seconds gauge\n\
         onecat_regular_decode_avg_step_seconds{{model=\"{escaped}\"}} {:.6}\n",
        sp.draft_proposed,
        sp.draft_accepted,
        sp.verified_tokens,
        sp.delivered_tokens,
        sp.trimmed_tokens,
        accept_ratio,
        avg_round_s,
        // The engine records width k at rounds_by_k[k - 1] (telemetry.rs, k in 1..=8).
        sp.rounds_by_k[0],
        sp.rounds_by_k[1],
        sp.rounds_by_k[2],
        sp.rounds_by_k[3],
        sp.rounds_by_k[4],
        sp.rounds_by_k[5],
        sp.rounds_by_k[6],
        sp.rounds_by_k[7],
        sp.regular_decode_steps,
        sp.regular_decode_tokens,
        regular_avg_step_s,
    );
}

/// Appends vLLM-compatible speculative-decoding draft/accepted token counters so
/// Prometheus scrapers and benchmark harnesses reading `vllm:spec_decode_*` work out of the box.
pub(super) fn append_vllm_spec_compat(out: &mut String, escaped: &str, sp: &SpecTelemetryStats) {
    let _ = write!(
        out,
        "# HELP vllm:spec_decode_num_draft_tokens_total Cumulative draft tokens proposed (vLLM compat).\n\
         # TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
         vllm:spec_decode_num_draft_tokens_total{{model_name=\"{escaped}\"}} {}\n\
         # HELP vllm:spec_decode_num_accepted_tokens_total Cumulative draft tokens accepted (vLLM compat).\n\
         # TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
         vllm:spec_decode_num_accepted_tokens_total{{model_name=\"{escaped}\"}} {}\n",
        sp.draft_proposed, sp.draft_accepted,
    );
}

/// Appends SGLang-aligned scheduler phase, preemption, queue-wait & Decode ITL Prometheus metrics.
pub(super) fn append_scheduler_telemetry(
    out: &mut String,
    escaped: &str,
    sc: &SchedulerMetricsSnapshot,
) {
    let pf_ratio = sc.prefill_time_share_pct / 100.0;
    let dec_ratio = sc.decode_time_share_pct / 100.0;
    let _ = write!(
        out,
        "# HELP onecat_scheduler_prefill_yields_total Cumulative prefill-to-decode yields protecting active decoder ITL.\n\
         # TYPE onecat_scheduler_prefill_yields_total counter\n\
         onecat_scheduler_prefill_yields_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_scheduler_preemptions_total Cumulative KV OOM sequence preemptions back to waiting queue.\n\
         # TYPE onecat_scheduler_preemptions_total counter\n\
         onecat_scheduler_preemptions_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_scheduler_prefill_time_share_ratio Fraction of GPU step time spent in Pure-Prefill [0..1].\n\
         # TYPE onecat_scheduler_prefill_time_share_ratio gauge\n\
         onecat_scheduler_prefill_time_share_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_scheduler_decode_time_share_ratio Fraction of GPU step time spent in Pure-Decode [0..1].\n\
         # TYPE onecat_scheduler_decode_time_share_ratio gauge\n\
         onecat_scheduler_decode_time_share_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_scheduler_queue_wait_ms Rolling scheduler admission queue-wait latency quantiles in milliseconds.\n\
         # TYPE onecat_scheduler_queue_wait_ms gauge\n\
         onecat_scheduler_queue_wait_ms{{model=\"{escaped}\",quantile=\"0.5\"}} {:.3}\n\
         onecat_scheduler_queue_wait_ms{{model=\"{escaped}\",quantile=\"0.95\"}} {:.3}\n\
         # HELP onecat_scheduler_itl_ms Rolling per-sequence inter-token decode latency quantiles in milliseconds.\n\
         # TYPE onecat_scheduler_itl_ms gauge\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.5\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.95\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.99\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"max\"}} {:.3}\n",
        sc.prefill_yields,
        sc.preemptions_total,
        pf_ratio,
        dec_ratio,
        sc.queue_wait_p50_ms,
        sc.queue_wait_p95_ms,
        sc.itl_p50_ms,
        sc.itl_p95_ms,
        sc.itl_p99_ms,
        sc.itl_max_ms,
    );
}

/// Builds the `/v1/1cat/status` `prefix_cache.l3` JSON payload (disabled shape when `None`).
pub(crate) fn build_l3_prefix_status(m: Option<L3PrefixMetrics>, dir: &str) -> Value {
    m.map_or_else(
        || json!({ "enabled": false, "dir": dir }),
        |m| {
            json!({
                "enabled": true,
                "dir": dir,
                "entries": m.entries,
                "bytes_used": m.bytes_used,
                "max_bytes": m.max_bytes,
                "hits": m.hits,
                "misses": m.misses,
                "validate_failures": m.validate_failures,
                "writes": m.writes,
                "write_bytes": m.write_bytes,
                "read_bytes": m.read_bytes,
                "evictions": m.evictions,
                "last_hit_ms": m.last_hit_ms,
                "chain_boundaries": m.chain_boundaries,
            })
        },
    )
}

/// Appends persistent SSD L3 prefix-cache Prometheus metrics when the disk tier is enabled.
pub(super) fn append_l3_prefix_telemetry(out: &mut String, escaped: &str, l3: &L3PrefixMetrics) {
    let _ = writeln!(
        out,
        "# HELP onecat_l3_prefix_entries Committed persistent SSD L3 prefix-cache entries.\n\
         # TYPE onecat_l3_prefix_entries gauge\n\
         onecat_l3_prefix_entries{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_bytes_used Bytes currently occupied by persistent SSD L3 entries.\n\
         # TYPE onecat_l3_prefix_bytes_used gauge\n\
         onecat_l3_prefix_bytes_used{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_max_bytes Configured persistent SSD L3 budget in bytes.\n\
         # TYPE onecat_l3_prefix_max_bytes gauge\n\
         onecat_l3_prefix_max_bytes{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_hits_total Cumulative L3 SSD prefix entries validated and restored.\n\
         # TYPE onecat_l3_prefix_hits_total counter\n\
         onecat_l3_prefix_hits_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_misses_total Cumulative L3 SSD prefix lookups that missed or failed validation.\n\
         # TYPE onecat_l3_prefix_misses_total counter\n\
         onecat_l3_prefix_misses_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_validate_failures_total Cumulative L3 SSD entries discarded by checksum validation.\n\
         # TYPE onecat_l3_prefix_validate_failures_total counter\n\
         onecat_l3_prefix_validate_failures_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_writes_total Cumulative L3 SSD entries committed.\n\
         # TYPE onecat_l3_prefix_writes_total counter\n\
         onecat_l3_prefix_writes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_write_bytes_total Cumulative bytes written to the L3 SSD tier.\n\
         # TYPE onecat_l3_prefix_write_bytes_total counter\n\
         onecat_l3_prefix_write_bytes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_read_bytes_total Cumulative bytes validated/read from the L3 SSD tier.\n\
         # TYPE onecat_l3_prefix_read_bytes_total counter\n\
         onecat_l3_prefix_read_bytes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_evictions_total Cumulative L3 SSD entries evicted by the LRU cap.\n\
         # TYPE onecat_l3_prefix_evictions_total counter\n\
         onecat_l3_prefix_evictions_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_l3_prefix_last_hit_ms Duration of the last validated L3 SSD prefix hit in milliseconds.\n\
         # TYPE onecat_l3_prefix_last_hit_ms gauge\n\
         onecat_l3_prefix_last_hit_ms{{model=\"{escaped}\"}} {:.3}",
        l3.entries,
        l3.bytes_used,
        l3.max_bytes,
        l3.hits,
        l3.misses,
        l3.validate_failures,
        l3.writes,
        l3.write_bytes,
        l3.read_bytes,
        l3.evictions,
        l3.last_hit_ms,
    );

}
