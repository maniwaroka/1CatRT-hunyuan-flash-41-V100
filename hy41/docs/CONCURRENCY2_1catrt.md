# Hy4.1 / 1CatRT two-request concurrency (1P1D, 2P)

Date: 2026-12-28 (Asia/Shanghai). Status: implemented and verified on 4×V100-SXM3-32GB
(TP4, PP1, `pack-tp4-full`, FP16 KV, Host-KV 24 GiB, L3 64 GiB, `--max-context 524288`,
planner `prefill_chunk=2048`, DFly MTP7, eager, `ONECAT_DISABLE_NVLINK=1`).

## What changed

- **Per-sequence IndexPool banks** (`onecat-models/src/hy41_flash/`): removed the
  `--max-concurrency 1` startup guard; `d_idx_pooled` / `d_idx_tail_ik` now hold
  `[bank][DSA layer][...]` with `banks = max_batch` (2 × ~402 MiB at 512K context). Host
  state is per bank; every DSA layer pools/queries each sequence's token slice separately
  (`indexer_pool_update`, `indexer_select`, `indexer_decode_sparse_gather` all take
  `seq_idx/q_start/q_len`). Attention selection rows use the global token-row offset.
- **Prefix snapshots per bank**: `restore_gdn_states` / `save_gdn_states` /
  `save_state_tails` resolve the sequence's bank from its active state slot and copy to/from
  that bank. `Hy41IndexerPrefixCache` slot format is unchanged (L3 blobs compatible).
- **DFly MTP with 2 concurrent requests**: initially batch-1; now upgraded to **two-way MTP
  (`DFLY_MAX_BATCH=2`)** so both parallel decoders hold an `mtp_slot` and run speculative
  decode every round. A stable `mtp_slot -> bank` map follows each request as the scheduler
  rotates GDN slots; committed out-slots are rebound in `execute_mtp_sync` so prefix saves
  in the next dispatch resolve. The scheduler reports all MTP-freed GDN slots through
  `released_gdn_slots` so the runner can retire bank mappings.
- **Multimodal isolation**: Hy41's 3D-MRoPE/host table is single-sequence, so the scheduler
  keeps vision/MRoPE requests exclusive for `ModelFamily::Hy41Flash` (they still run on the
  normal path; text requests batch up to `max_concurrency`). A fresh text prompt clears
  stale VLM pooled-key MRoPE state.
- **Deploy**: `run_hy41_service.sh` accepts `MAX_CONCURRENCY` (default **2**; set 1 to
  restore the old single-stream reservation).

## Measured results (HTTP streaming `/v1/completions`, greedy, 4×V100)

| Scenario | Result |
|---|---|
| Solo cold 16K prompt, 16 gen | TTFT **6.51 s** (2458 prefill tok/s) |
| **2P** two cold 16K prompts (16 gen each), concurrent | TTFT **7.14 s / 13.04 s**, wall 13.36 s, aggregate **2465 prefill tok/s**; token texts identical to cached solo replay |
| **2P** two cold 2.5K prompts | TTFT **2.09 s / 2.06 s**; repeat (prefix cache hit 2496/2624) **0.048 s / 0.121 s** |
| **1P1D** A decodes (512 tok, ignore_eos, 129-tok prompt) + B cold 16K prefill | A tokens identical to solo; solo A TPOT 10.8 ms (max gap 73 ms) → concurrent TPOT **24.0 ms** avg, max gap **1.37 s**; B TTFT **8.08 s** vs solo 6.51 s |
| 12× concurrent-pair stress (varying lengths, early-finishing stream) | 24/24 requests ok, no bank/slot errors |

1P1D uses the engine's phase-separated scheduler (pure prefill chunk steps interleaved with
pure decode steps): decode tokens arrive in MTP bursts separated by prefill chunks
(~0.25–0.5 s), so average TPOT rises during a concurrent long prefill, but the decode
output stays bit-identical and B's prefill issues no engine errors. A final cold 16K
endpoint L3 export (~0.5 s) adds to the largest decode gap. True same-step P+D overlap
would need a prefill lane or mixed P+D batch (not enabled on this full-pack V100 setup).

## Real two-agent DSH test (2026-12-28)

Two `dsh --profile headless` agents using provider `hy41-local` / model `hybrid` were run
concurrently against the same service. Agent A fixed a buggy `sum.py` (`*=` → `+=`) and
reported `95`; Agent B fixed a buggy `check.py` key (`prot` → `port`) and reported port
`18000` / `max_concurrency=2`. Both agents used read/edit/bash tool loops and sent multiple
chat-completion turns (including DSH auxiliary/session-title calls; `inflight` peaked at 3–4
HTTP requests, with engine `max_concurrency=2` queueing the rest).

- Isolated test service: 3 consecutive concurrent pairs, all `rc=0`, correct files/stdout;
  repeated pair wall times 29.4 s and 18.2 s (first cold, later warm/shared-prefix).
- Production `hy41-service` (`:18000`, 512K, L3 production cache): concurrent pair
  completed in **24.49 s**, both `rc=0`, files `95` and `18000`, zero engine errors.
- Addressing failures found by this test required stable request-ID bank ownership:
  the engine now passes each step's `seq_ids` and the complete active request list into
  the runner (`set_active_seqs` hook + step-dispatch metadata), and IndexPool banks are
  owned/reconciled by those IDs instead of rotating GDN slots. All scheduler GDN-slot
  recycle paths also notify `release_gdn_slots`; DFly candidate output slots are aliased
  to their request's bank so decode-frontier state saves always resolve.

## Waiting signal (queued/overflow requests)

Streaming `/v1/chat/completions` and `/v1/completions` emit an SSE `data:` chunk every 1s
while the request has not produced its first token (queued behind the 2 active slots or in
long prefill): `choices: []`, `waiting: true`, `elapsed_ms`, `waiting_reqs`, `running_reqs`.
The stream timeout/progress state is retained across waiting chunks. With four simultaneous
requests, two run in parallel and two receive waiting chunks until a slot frees.

## Two-way DFly MTP (`DFLY_MAX_BATCH=2`, 2026-12-28)

- `DFLY_MAX_BATCH=2`; batch-2 target verify processes both sequences' `k+1` verify rows in
  one multi-sequence step (2 × 8 = 16 rows; `logit_rows_cap = DFLY_MAX_VERIFY_TOTAL`).
  Draft blocks run per sequence sequentially using per-slot `h_prev`, `topk_prev` and
  `topk_prev_layers`; the 42-layer target verify is batched (the expensive part).
- Capture/rollback buffers are per-sequence: hidden/top-k capture rows are indexed
  `seq * num_verify + row`; IndexPool `pre_tail` / `ik_rows` and rollback masks are
  per-seq; Engram replay and committed out-slot binding are done per sequence.
- `state_slot_count` becomes `2 + 8 + 2*(7+1) = 26`; all pre-existing 26-slot accounting
  still holds.
- Measured on the test service (2×192-token decode, seeds/warm prefix, `ignore_eos`,
  `/v1/completions`): pair aggregate `213–251 tok/s` vs sequential solo `161–167 tok/s`,
  i.e. **1.33–1.53× decode throughput**; per-stream TPOT rises from `5.2–7.2 ms` (solo) to
  `7.8–8.9 ms` while both finish together. A round takes ~35–50 ms rank-0 wall for both
  sequences (draft ~8–9 ms total, target verify ~27–30 ms) vs ~35 ms for one sequence.
- Greedy tokens can still drift from a solo MTP run after long outputs because target
  verify GEMM M-geometry differs (batch M=16 vs M=8); the same drift exists for batched
  decode in general and is not a state/rollback error (short/medium outputs match).
- Fixed during testing: two simultaneous prefix-cache hits (L1 or L3) could allocate the
  same IndexPool bank during sequential restore because the bank was still unowned after
  its first restore; `ensure_indexer_bank_for_slot`/`bind_indexer_seq` now skip banks
  reserved by live/restored slots. Verified with repeated concurrent pairs (cached=176)
  and after a service restart (two simultaneous L3 SSD hits).

## Known limits

- Two long decoders now both use MTP, but the two draft blocks are still executed
  sequentially (~8–9 ms total for a pair); batching the 5-layer draft would only save a
  few ms per round. Per-stream latency is higher than a solo stream while aggregate decode
  throughput improves.
- Multimodal requests are serialized with respect to other requests (Hy41 only).
- `--max-concurrency 2` reserves one extra 402 MiB IndexPool bank; the dynamic L1 hot KV
  pool still resolved 3690 blocks (cap) with 2.13 GiB free at startup in this test.
- 2P long prompts keep SRPT chunk ordering (first prompt completes its chunks first, the
  second finishes near 2× solo TTFT); aggregate prefill throughput is unchanged.
- The two-way MTP path was verified with short prompts, 3.5K-token prompts (gather-all
  verify) and 12K-token prompts (union-compact verify); no engine errors or rollback
  mismatches. Greedy output equality vs solo is expected for short outputs only (see
  M-geometry note above).

## Verification

- `cargo test -p onecat-models --lib hy41_flash`: 26 passed, 1 ignored.
- `cargo test -p onecat-engine --lib`: 355 passed, 6 ignored (includes scheduler/VLM tests).
- Release build + image `1catrt-hy41:2.1.0-conc2`; live service smoke: 2P cold/cached,
  1P1D overlap, 2D 256-token, 12× pair stress, vision+text concurrent (image request
  serialized, no engine error).
- Final production image `1catrt-hy41:2.1.0` rebuilt from the fixed binary and
  `hy41-service` restarted with `--max-concurrency 2`; `/health` ok and the real two-agent
  test above passed on it.
- Two-way MTP verification (2026-12-28): pair/solo decode benchmark above; 4-request
  queueing test (2 active + 2 waiting chunks, all ok); repeated concurrent prefix-cache
  hits (L1 ready, no IndexPool state mismatch); restart + two simultaneous L3 SSD hits;
  3.5K and 12K token long-prompt pairs; two-agent DSH rerun on the final build.

## Long-context decode decay and optimizations (2026-12-28)

### Quantified baseline

Clean API benchmark (`deploy/1catrt/api-bench`, random-token prompts, greedy, max_tokens=64):

| Case | TTFT | Prefill tok/s | TPOT | Decode tok/s |
|---|---:|---:|---:|---:|
| solo 4K | 2.153 s | 1872.5 | 11.64 ms | 85.92 |
| solo 256K | 208.87 s | 1254.8 | 31.67 ms | 31.58 |
| 2-conc 4K | 3.97 s (first) | 1066.6 | 55.22 ms | agg 51.45 |
| 2-conc 256K | 338.6 s (first) | 858.9 | 53.93 ms | agg 63.12 |

4K -> 256K single-stream: TPOT x2.72, decode throughput -63%; prefill tok/s -33%.
The 2-concurrent 256K wall time (446 s) is dominated by the two 256K prefills
(second TTFT 445 s), not by decode (decode aggregate 63.1 tok/s).

Same-prompt controlled sweep (`/v1/completions`, ignore_eos, 64 tokens, fresh service):

| Context | MTP-off step | MTP-on round | MTP-on TPOT | Tokens/round |
|---:|---:|---:|---:|---:|
| 4K | 21.74 ms | 50.5 ms | 11.4 ms | 4.43 |
| 16K | 21.62 ms | 49.5 ms | 10.2 ms | 4.85 |
| 65K | 24.49 ms | 59.5 ms | 13.2 ms | 4.50 |
| 131K | 26.80 ms | 70.4 ms | 16.8 ms | 4.20 |
| 262K | 32.44 ms | 79.9 ms | 38.0 ms | 2.10 |

Round/step time grows ~40-58% from 4K to 256K; TPOT additionally depends strongly
on generated-content draft acceptance (delivered/round ranged 2.1-6.3 across random
prompts). At 262K on the tested prompt MTP-on TPOT (38 ms) was even worse than MTP-off
(32.4 ms), so fixed k=7 is not always optimal.

### Stage breakdown (single-stream MTP verify, 8 tokens, profiled build)

| Stage | 16K | 131K | 262K |
|---|---:|---:|---:|
| DSA sparse attention (12 layers) | 10.4 ms | 15.6 ms | 21.5 ms |
| SWA dense attention (30 layers) | 15.0 ms | 15.0 ms | 16.4 ms |
| MLP/MoE (42 layers) | 13.3 ms | 13.4 ms | 13.6 ms |
| Engram host gather+GPU | 1.4 ms | 1.5 ms | 15-33 ms (baseline, single-thread) |

DSA sub-components at 262K: `indexer_select` ~0.48 ms/layer x12 = 5.8 ms;
`indexer_pool_update` ~0.07 ms/layer; `dfly_verify_union_prepare` (union + gather +
sync) ~0.10 ms/layer; union key count 3.2K-9.4K; the rest is sparse attention/gather
over the union plus attention projections (constant part).

**Conclusion: the context-scaling compute decay is directly tied to the sparse DSA
attention path** (12 DSA layers vs 30 context-independent SWA layers and constant
MLP/MoE): IndexPool top-k selection grows with pool count, the verify union grows to
several thousand keys, and above the 3690-block (59,040-token) GPU hot capacity the
union gather reads authoritative Host-KV pages over PCIe. Indexer/union work and
host gather are why DSA doubles while SWA/MLP stay flat. The 256K Engram spike is a
separate host-I/O effect (random preads from the 66 GB Engram sidecar after page-cache
eviction), not sparse attention.

### Optimizations applied

1. **Adaptive dynamic K for Hy41 DFly** (`onecat-plan/src/capabilities.rs`
   `supports_dynamic_k: true`). The standard adaptive controller now uses DFly tiers
   `[7, 3, 1]`: retains k=7 on normal/high acceptance, shrinks to k=3 or 1 after
   sustained low acceptance (long-context / hard outputs), and recovers on high
   acceptance. Smaller k directly cuts the DSA verify queries (8 -> 2/4), union size,
   sparse gathers and attention work, and avoids fixed k=7 being slower than ordinary
   decode. DFly supports all k in 1..=7; state slots stay sized for max k=7.
2. **Parallel Engram sidecar preads** (`hy41_flash/engram.rs`): small-batch
   decode/verify gathers (16-128 rows/layer) previously used one worker (serial preads);
   now fan out over the shared rayon pool (`n.ceil/16` rows per task, up to 16 tasks),
   with no per-call thread spawn. Profiled Engram stage at 256K: 15-33 ms -> ~6 ms.

### Results after optimization (final clean image, L3-warm same prompt)

| Context | Before TPOT / round | After TPOT / round | Improvement |
|---:|---:|---:|---:|
| 4K | 11.41 ms / 50.5 ms | 10.83 ms / 44.8 ms | -5% TPOT, -11% round |
| 131K | 16.64 ms / 69.9 ms | 16.67 ms / 61.8 ms | neutral TPOT, -12% round |
| 262K | 32.1-34.3 ms / 67.5-72.1 ms (warm); 38.0 ms / 79.9 ms (cold) | 28.4-30.6 ms / 57.7-62.1 ms | -11..-17% TPOT warm, -25% vs cold; decode 29-31 -> 33-35 tok/s |

Dynamic K width distribution over the validation run: k=7 41 rounds, k=3 54, k=1 16.
Production validation: 4K single 8.09 ms TPOT / 123.6 tok/s (high-accept prompt);
two real DSH agents wall 32.49 s (`rcA=rcB=0`, files 95/18000) vs 45.04 s before
these optimizations and 56.34 s in queued mode; no engine errors.

Remaining cost at 262K is the DSA union/gather over Host-KV plus indexer selection
at 65K pools; further gains would require a faster host sparse gather (CPU gather +
bulk H2D) or a faster multi-CTA indexer top-k kernel, or FP8/HQ8 KV codec to halve
host bytes.

## Approaching ideal DSA: decode-frontier checkpoint throttle + tuned adaptive K (2026-12-28)

### Second bottleneck found: per-block decode-frontier snapshots

Round timestamps for a 256K k=1 request showed engine rounds at ~38 ms, but external
round-to-round gap was ~49 ms on average: periodic stalls of 73 ms (twice) and 301 ms
(every ~8-9 rounds, i.e. every 16-token block boundary). These were rolling decode-frontier
IndexPool snapshots (`decode_snapshot.rs`): each checkpoint copies the full 12-layer
IndexPool state for the whole prefix, ~0.75 KiB per context token (~201 MB at 256K), and
the scheduler saved one at every block boundary.

Fix: `decode_frontier_should_save(kv_len)` scales the checkpoint interval with context:
- <=8K: every block (unchanged short-context behavior)
- 16K: every 2 blocks; 32K: every 4 blocks; 64K: every 8 blocks; 128K: every 16 blocks
- 256K: every 32 blocks (512 tokens); 80K: ~10 blocks (160 tokens)

The latest aligned boundary is still saved and used by next-turn prefix reuse; only the
intermediate per-block snapshots are thinned out.

Measured fixed-k=1 at 256K (same prompt, L3-warm):
- before: round 50.8 ms, TPOT 26.6 ms, decode 37.6 tok/s
- after:  round 39.5 ms, TPOT 20.7 ms, decode 48.4 tok/s  (-22% TPOT, +29% decode)

### Fixed-k cost curve at 256K (after checkpoint throttle)

| Fixed k | Round | Tokens/round | TPOT | Decode |
|---:|---:|---:|---:|---:|
| 1 | 39.5 ms | 1.91 | 20.7 ms | 48.4 tok/s |
| 3 | 47.1 ms | 2.03 | 23.2 ms | 43.2 tok/s |
| 7 | 61.0 ms | 2.10 | 29.0 ms | 34.4 tok/s |

With low draft acceptance, k=1 is fastest even though k=7 yields slightly more tokens per
round; the fixed-k cost grows faster with k than the generic roofline (actual k7/k1 = 1.54x).

### Hy41-tuned adaptive K

`ModelFamily::Hy41Flash` now enables Hy41-specific adaptive-K tuning:
- greedy decoding uses online measured round prices (`priced_width_in`) instead of the generic
  deterministic roofline selection, so it locks onto the measured fastest k per context bucket;
- disables right-censored optimistic tail lifting for Hy41 (a k=1 full-accept round no longer
  inflates k=7 survival and bounces the width back up);
- requires 4 recovery rounds before probing mid_k from k=1 and probes mid_k before max_k;
- drops mid_k -> min_k when EMA < 0.42 (tail-limited acceptance), keeping k=7 at high acceptance.

At 256K the width distribution converged to k=1 for ~50/64 rounds (only initial rounds at
k=7/3), vs the previous oscillation. Results (dynamic K, L3-warm):
- 256K: TPOT 21.4-22.6 ms, round 42.1-44.4 ms, decode 44-47 tok/s
  (baseline warm 32.1-34.3 ms / 67.5-72.1 ms / 29-31 tok/s; cold 38.0 ms / 79.9 ms / 26.3 tok/s)
  => **-34..-46% TPOT and +50..80% decode throughput vs original baseline**
- 80K (high acceptance): k=7 retained, TPOT 9.5 ms, round 54.4-54.9 ms, decode ~105 tok/s
- 4K: TPOT 9.5 ms, round 54.3 ms, decode ~105 tok/s
- Production validation (final optimized build): 4K single 8.15 ms TPOT / 122.7 tok/s
  (high-accept prompt); two DSH agents wall 32.7 s, both rc=0, files 95/18000, no engine errors.

Engine-side only; forward/DFly kernels unchanged in this round. Remaining gap to short-context
speed is dominated by fixed weight reads at long context (SWA/MLP ~26 ms at k=2 rows) plus
DSA `indexer_select` (~3.8 ms/round at 256K for 2 queries, 12 layers) and Host-KV sparse gather;
further gains would need a faster multi-CTA indexer top-k, CPU-gather + bulk H2D for host KV,
or FP8/HQ8 KV (halves PCIe bytes, requires quality validation).

## HQ8 KV evaluation (2026-12-28)

Tested `KV_CODEC=hq8` (authoritative Host/L3 pages 389,760 B vs FP16 774,144 B; 66,117
virtual blocks / 1,057,872 tokens; GPU hot pool stays FP16, fast path exact):

| Metric | FP16 optimized | HQ8 |
|---|---:|---:|
| 256K solo L3-warm TPOT / round / decode | 21.4-22.6 ms / 42-44 ms / 44-47 tok/s | **19.48 ms / 39.6 ms / 51.3 tok/s** |
| 256K solo cold TPOT / round | (not re-run) | 20.93 ms / 42.5 ms |
| 80K solo TPOT / round / decode | 9.58 ms / 54.9 ms / 104 tok/s | **8.74 ms / 50.0 ms / 114 tok/s** |
| 4K after long overflow | 9.5 ms / 105 tok/s (high-accept) | 13.38 ms / 74.7 tok/s (drift) |
| two DSH agents (after overflow) | 32.7 s | 39.0 s |

Single long-context decode gains ~9-12% (and L3/state size halves), but above the hot
pool (3,690 blocks = 59K tokens) HQ8 is lossy: prior acceptance report records 5
near-tie / 13 hard flips on 100K random needles; post-overflow short/agent requests
can slow down or drift. **Default remains FP16**; `run_hy41_service.sh` now selects
`l3-cache-hq8` automatically for non-fp16 codecs (explicit `L3_DIR` overrides), so HQ8
can be enabled with `KV_CODEC=hq8` and rolled back without mixing L3 entries.

## GPU hot-KV pool expansion (2026-12-28)

Default hot pool raised from 3,690 blocks (59,040 tokens) to **5,600 blocks (89,600 tokens)**
with `HY41_HOT_RESERVE_GB` lowered 2.0 -> 0.5. Memory math per V100-32GB: fixed
weights/scratch ~27.7 GiB, usable ~31.7 GiB, hot 5,600 x 756 KiB = ~4.14 GiB, leaving
**603 MiB free** after startup; measured constant through 256K cold prefill/decode, 80K,
4K and two concurrent DSH agents (no OOM). 83K agent contexts (5,195 blocks) now fit
entirely in the FP16 GPU fast path with ~400 blocks margin.

| Measurement | Hot 3690 (overflow) | Hot 5600 |
|---|---:|---:|
| Fresh 80K TPOT / round / decode | 9.58 ms / 54.9 ms / 104 tok/s | **8.15 ms / 46.7 ms / 122.6 tok/s** |
| 256K cold TPOT / round | — | 21.07 ms / 41.5 ms |
| 256K L3-warm TPOT / round / decode | 21.4-22.6 ms / 42-44 ms / 44-47 tok/s | **20.04 ms / 39.4 ms / 49.9 tok/s** |
| 4K after long overflow | 9.5 ms / 105 tok/s | 11.81 ms / 84.7 tok/s |

256K/512K still do not fit on GPU (256K FP16 KV = 16,384 blocks = ~12.1 GiB/GPU); they
remain mostly in pinned Host-KV. Going beyond 5,600 leaves <550 MiB free and is not
recommended without re-measuring peak VRAM. Rollback: `HY41_HOT_BLOCKS=3690
HY41_HOT_RESERVE_GB=2.0`.

## GPU memory distribution audit (2026-12-28, hot=5600, FP16, full pack)

`nvidia-smi` per V100-32GB: **31,892 MiB used / 603 MiB free / 32,768 MiB total**
(273 MiB driver-reserved; free = our 0.5 GiB hot-pool reserve + ~90 MiB).

| Component | Per GPU | Notes |
|---|---:|---|
| Weight arena | ~24,719 MiB (24.14 GiB) | full pack: HQ8 dense + QPN2 experts + replicated vision (0.933 GB) + DFly (~0.57 GB); rank0 reads 25.92 GB, ranks1-3 read 22.72 GB + NVLink broadcast; arena equal on all ranks |
| GPU hot KV pool | 4,134 MiB | 5,600 blocks x 756 KiB = 89,600 tokens FP16 fast path |
| Fixed device buffers | 2,335 MiB | see breakdown below |
| Residual (CUDA context / allocator / DFly/vision/mrope scratch) | ~700 MiB | difference between observed used and weights+buffers+hot |
| Free reserve | 603 MiB | 0.5 GiB reserve target |

Largest fixed buffers (sum 2,335 MiB):
- `d_idx_pooled` **768 MiB**: 2 seq banks x 12 DSA layers x 131,074 pools x 128 FP16
  (full 512K-context IndexPool state; second bank is for max_concurrency=2).
- `d_kv_exp_dsa` **448 MiB**: 65,536-key DSA prefill attention segment scratch.
- `d_kv_gather` 72 + `d_kv_cmpr_g` 64 + `d_kv_kpe_g` 8 + `d_kv_exp_swa` 35 = **179 MiB**.
- `rope_cache_dsa` + `rope_cache_swa` **256 MiB**: two FP32 [524,288, 64] tables.
- `d_attn_prefill_ws` **150 MiB**: prefill bitsets sized for 512K context.
- `workspace` **128 MiB**; `idx_scores` 64 MiB; stream/MLP buffers ~300 MiB;
  `idx_sel` 16 MiB; etc.

### Unnecessary / optional occupancy

1. **Vision tower weights 0.933 GB/rank (3.7 GB across 4 GPUs).** The full pack
   replicates 441 `vit.*` tensors on every rank. If no image inputs are served, 
   `ONECAT_VISION=0` drops them at load (verified: `freed_gb=0.933` rank0-3;
   free rose 603 -> 1,493 MiB at hot=5600). With vision off, hot=6,900 blocks
   (110,400 tokens) starts healthy with 567 MiB free (startup/health verified, not
   long-stress tested). Keep vision on if multimodal requests are needed.
2. **512K-context buffers (~619 MiB)** if 512K support is not required: lowering
   `MAX_CONTEXT` to 262,144 halves `d_idx_pooled` (-384 MiB), rope caches (-128 MiB),
   `d_attn_prefill_ws` (-75 MiB) and `idx_scores` (-32 MiB), enabling ~840 more hot
   blocks (~13K tokens). Trade-off: no 512K contexts.
3. **DSA prefill segment scratch (~296 MiB)** if `HY41_ATTN_SEG_KEYS` is halved
   65,536 -> 32,768 (more online-softmax segments; prefill speed must be re-tested;
   not applied). Frees `d_kv_exp_dsa` -224, `d_kv_gather` -36, `d_kv_cmpr_g` -32,
   `d_kv_kpe_g` -4 MiB.
4. **DFly/MTP weights (~0.57 GB/rank)** only if MTP is disabled (`MTP_STEPS=0`),
   which costs a large decode-throughput regression; keep for MTP.
5. Not waste: hot KV pool (4.0 GiB fast path), 24 GiB shared pinned Host-KV slab
   (host RAM, not GPU), 603 MiB free reserve, and the 2-bank IndexPool state needed
   for two-way concurrency.

`run_hy41_service.sh` now forwards `ONECAT_VISION` (default 1) so text-only mode can
be enabled without editing the docker invocation.

## Agent TTFT: RAM prefix tiers, shared-only SSD backup, async disk writes (2026-12-28)

Goals from the operator: optimize agent TTFT; use more system memory; the SSD should keep
only the agent shared prefix; non-shared prefixes still need cross-restart persistence;
hot prefix slots live in RAM; disk-cache writes must be asynchronous so they never block
TTFT.

### New prefix stack (defaults in `run_hy41_service.sh`)

| Tier | Capacity | Storage | Role |
|---|---|---|---|
| GPU hot KV | 5,600 blocks = 89,600 tokens | V100 VRAM (FP16) | exact fast path |
| Host-KV (active KV + prefix KV) | **48 GiB = 66,576 blocks / 1,065,216 tokens** | pinned host RAM, interleaved over both NUMA nodes (`CPUSET_MEMS=""`) | hot/private conversation prefixes + LRU working set |
| Hy41 IndexPool prefix snapshots | **128 slots** (`HY41_PREFIX_SLOTS=128`) | host RAM (`Hy41IndexerPrefixCache`, lazy) | state for prefix hits; eliminates state-slot evictions |
| Hot L3 | **24 GiB** (`L3_GB=24`, `L3_DIR=/dev/shm/hy41-l3-hot`) | host tmpfs (`/dev/shm`, RAM) | evicted hot/private prefixes; survives **service/container** restarts |
| Shared L3 backup | only the protected shared-prefix entry (~249 MB current) | SSD (`l3-cache-shared`) | survives host reboot; **SSD never stores private prefixes** |

Old 52 GiB SSD `l3-cache` (16 private/shared entries) was removed after migrating the
protected shared entry and the 5 newest agent prefixes into the RAM L3. `l3-cache-shared`
now contains only `entries/d0f611ff257caa41` (the DSH shared system/tool prefix).
`ONECAT_L3_SHARED_BACKUP_DIR` connects the L3 cache to the SSD backup root; on boot, if the
RAM L3 lost the protected entry, it is restored from the SSD backup before scanning.

### Asynchronous SSD backup writes

`L3DiskCache::backup_shared_entry` copies the protected shared entry to the SSD in a
background thread (`l3-shared-backup`). A generation counter invalidates any older queued
copy when the shared prefix changes; backup copies are serialized under a mutex and the
backup root is pruned to the current shared hash; repeated observations of the same
already-backed-up shared prefix are a no-op. The first-token path never waits for the SSD
copy. `remove_shared_backup` is likewise backgrounded. Unit test
`shared_prefix_backup_restores_into_empty_ram_cache_and_holds_only_shared` covers backup,
RAM loss, restoration, and private-entry exclusion; end-to-end promotion log:
`L3 shared prefix 069e3198... mirrored to SSD backup ... (async)` with no TTFT stall.
Main L3 writes go to tmpfs (RAM, not disk) and remain on the step at RAM speed.

### Agent TTFT measurements

Synthetic agent workload: shared prefix 8,192 tokens, per-conversation unique body
8,192 tokens, turn-2 appends 512 tokens (4 conversations). All timings are streamed TTFT:

| Case | TTFT | Cached prompt tokens |
|---|---:|---:|
| c0 turn1 cold 16K | 8.50 s | 0 |
| c0 turn2 warm follow-up | **0.54 s** | 16,368 |
| c1-c3 turn1 (shared 8K prefix hit) | 4.60-5.06 s | 8,192 |
| c1-c3 turn2 warm follow-up | 0.54-0.56 s | 16,368 |
| **After service restart**, replay turn2 | **0.90-1.68 s** | 16,368 (RAM-L3 hit) |

After restart the four L3 hits came from tmpfs (read 3.2 GB, `last_hit_ms=941`); c0 loaded
1,023 blocks from RAM L3, c1-c3 loaded only 511 unique-body blocks because the 8K shared
prefix was already back in the radix cache. `state_slots` stayed healthy (128 slots; 0
evictions during runs vs 32 slots full / 339 evictions before).

Production validation: two concurrent DSH agents **25.84 s** wall (`rcA=rcB=0`, outputs
`95` / `18000`), previous 29.49 s / 32.7 s; prefix cache hit rate 92.0%, L3 hit `73 ms`
for a DSH request; no errors. Memory after deploy: 76 GiB used / 48 GiB available, swap
5.1 GiB, 17-22 GiB RAM L3, 249 MB SSD backup; GPU 31,940 MiB used / 555 MiB free.

### Limits / notes

- Cross-restart persistence for private prefixes relies on host tmpfs, so it survives
  service/container restarts and `docker rm`/recreate while the host stays up; a **host
  reboot** keeps only the shared prefix (SSD backup) and requires re-warming private
  prefixes. Keeping private prefixes across host reboot too would require SSD snapshots,
  which conflicts with the "SSD only shared prefix" rule.
- Shared-prefix detection still requires the multi-tail branch to be observed twice and a
  checkpoint save to be planned; the existing `shared_prefix.bin` protection ensures it is
  never LRU-evicted while protected.

## Final prefix tiers: RAM hot L3 + 64 GiB persistent SSD mirror (supersedes shared-only SSD)

Operator requirements: cross-restart persistence must also write the host disk; the
persistent disk cache shares 64 GiB capacity; disk-cache eviction is by **size and last
access time** because small prefixes are cheap to restore.

### Architecture

| Tier | Capacity | Storage | Role |
|---|---|---|---|
| GPU hot KV | 5,600 blocks = 89,600 tokens | VRAM | exact fast path |
| Host-KV | 48 GiB = 66,576 blocks / 1,065,216 tokens | pinned host RAM (both NUMA nodes) | active/hot prefix KV |
| IndexPool snapshots | 128 slots | host RAM | prefix state |
| RAM L3 hot tier | 24 GiB (`L3_GB=24`, `/dev/shm/hy41-l3-hot`) | tmpfs | fast front cache for the shared 64 GiB logical cache |
| Persistent SSD mirror | **64 GiB shared** (`L3_MIRROR_GB=64`, `/mnt/.../l3-cache`) | host SSD | **all** prefixes (shared + private); survives service/container restart and **host reboot** |

- Every committed L3 entry is mirrored to the SSD by the serialized background worker
  `l3-ssd-mirror`; the token/TTFT path never waits on it. Cache hits prefer the RAM hot tier;
  on a RAM miss the scheduler looks up the SSD mirror (`lookup_mirror_candidate`), validates
  all bytes (`validate_mirror`), pins the mirror entry for the restore step, and loads it via
  the normal worker path (`L3LoadPlan.root`/`mirror`).
- On boot the protected shared-prefix entry is restored from SSD into the RAM tier if the
  RAM tier lost it; other SSD entries remain available through the mirror fallback (or are
  re-mirrored when re-committed to RAM).
- The old `l3-cache-shared` (shared-only) directory was removed; `/mnt/.../l3-cache` is the
  single 64 GiB persistent mirror (currently ~25 entries / 25.6 GiB).
- `/v1/1cat/status` and Prometheus now expose `l3.mirror.{entries,bytes_used,max_bytes,
  evictions}`.

### Eviction policy (SSD mirror)

`enforce_mirror_cap` runs after every mirror copy and evicts when mirror bytes >64 GiB.
Each entry gets a victim score `idle_seconds / size_MiB` (higher = evicted first):
- **older** and **smaller** prefixes are evicted first, since a small prefix is cheap to
  re-prefill/restore;
- large recently-used prefixes are retained (expensive to restore);
- the protected shared-prefix entry and entries pinned by an in-flight mirror load are never
  evicted; mtime/last-access is refreshed when a mirror entry is validated/loaded.
Unit tests: `ssd_mirror_persists_all_prefixes_and_restores_shared_into_empty_ram_cache`
and `mirror_eviction_prefers_old_small_entries_and_protects_shared`.

### Validation

- Isolated host-reboot simulation: populated RAM L3 + async SSD mirror with 4 agent
  conversations; deleted the RAM tmpfs directory and restarted. All 4 turn-2 replay
  requests hit the SSD mirror (`tier="ssd-mirror"`) with TTFT **0.87-1.09 s** (vs cold 8.5 s),
  validating full cross-host-restart prefix recovery. Shared-prefix restore from SSD into
  empty RAM is covered by unit tests and startup logic.
- Production after migration (22 existing entries -> mirror): two DSH agents **30.68 s**
  wall (`rcA=rcB=0`, outputs `95`/`18000`), shared DSH prefix `d0f611ff257caa41`
  (5,296 tokens) hit in the RAM tier in **65.6 ms**; prefix hit rate 91.9%; mirror grew
  asynchronously 22 -> 25 entries / 25.56 GiB of the 64 GiB budget; no engine errors.
- Memory after deploy: 80 GiB used / 45 GiB available; RAM L3 ~23 GiB; disk mirror ~24 GiB;
  GPU 31,940 MiB used / 555 MiB free.

The earlier shared-prefix-only SSD design (commit c11de88) is superseded: disk now carries
all prefixes within the shared 64 GiB persistent budget, with async writes and size+age
eviction.

## Chained prefix checkpoints across forks (2026-12-28)

Question: can chained prefixes make everything before a fork hit? Implemented a bounded
version: the scheduler already plans multi-scale checkpoint boundaries during prefill
(periodic stride ~8,192 tokens, adaptive doubling; max 16 slots/prompt, plus split/turn
boundaries and the protected shared prefix). Previously L3 only persisted
`CheckpointTier::Endpoint`; periodic/fork chain checkpoints lived only in the L1 host
snapshot slots. `scheduler/batch.rs` now persists **all** checkpoint tiers (Endpoint/Fork/
Periodic) through the RAM L3 hot tier and the async 64 GiB SSD mirror, so after eviction or
restart a later prompt can match the longest checkpoint hash on its block-hash chain before
its divergence point.

Verified with a 29,536-token prompt A (periodic chain at 8,192 / 16,384 / 24,576 +
endpoint 29,520) and prompt B = A[:20480] + 4,096 new tokens (fork at 20,480):

| Scenario | Pre-chain | Chain |
|---|---:|---:|
| A cold TTFT (29,536 tok) | 16.64 s | 17.60 s (+0.96 s, chain exports) |
| B after restart, fork at 20,480 | 11.01 s, cached=0 | **5.91 s, cached=16,384, L3 hit (`tier="ram"`)** |
| L3 entries saved for A | 1 (endpoint) | 4 (8K/16K/24K/endpoint) |

So B reuses everything up to the 16K chain checkpoint and only prefills the 4,096-token
gap to the fork plus its new suffix: **TTFT -46%**. The remaining gap exists because
IndexPool state snapshots grow with prefix length (~0.75 KiB/token; every block would be
O(n^2) storage); granularity is the checkpoint spacing (default 8K, adaptive for very long
prompts; shared-prefix and turn/fork boundaries add exact points when observed). If a new
prompt's root prefix differs before the first checkpoint (as in the 15:10 run where the
first block hashes did not match any cached chain), chaining cannot help.

Trade-off: chain entries multiply stored KV bytes per prompt and are exported synchronously
to the RAM hot tier during prefill (cold TTFT +~1 s on 29.5K; mirror copy remains async).
Fork-hit latency improves by ~5 s in the tested case. Production after chain deploy: two
DSH agents 26.19 s (`rcA=rcB=0`), shared d0f hit again at 5,296 tokens / 68 ms; L3 RAM
31 entries / 23.96 GiB, mirror 32 entries / 28.2 GiB of 64 GiB.

## Merged prefix pool + single-KV chain states (2026-12-28, supersedes RAM L3/mirror)

Feedback: the RAM hot L3 duplicated the prefix pool, SSD hits should read directly, and
per-boundary chain entries duplicated KV volume. Refactored accordingly (old caches cleared):

### Architecture

- **In-memory prefix pool only** = Host-KV 48 GiB pinned RAM (authoritative pages, written on
  every scatter) + 128 host IndexPool snapshot slots + GPU hot pool. The 24 GiB tmpfs L3 is
  gone; no second RAM copy of prefix KV/state.
- **Single persistent L3 = 64 GiB SSD** (`/mnt/.../l3-cache`). One entry per prompt:
  - `kv.r0.bin`: KV prefix stored **once** (full endpoint length)
  - `state.r0.bin`: endpoint IndexPool state
  - `chain_states.bin` + `chain.bin`: state-only snapshots at periodic/fork chain boundaries;
    each record has `{hash, tokens, n_blocks, state_offset/len/hash, kv_prefix_checksum}`
  - `meta`, `sum.r0` unchanged
- **Direct SSD reads**: on a chain-boundary hit (e.g. 16,384 of a 24,576 prompt), the scheduler
  validates only the KV prefix bytes + state slice and loads them directly from the parent
  entry's KV file and `chain_states.bin`; there is no RAM-L3 copy or SSD mirror hop.
- **Async direct SSD writes**: workers gather authoritative Host-KV pages (pinned memcpy, no
  GPU export) + state snapshots and hand off to a background thread that writes the SSD entry
  and atomically publishes `sum.r0`; the scheduler drains pending commits in the idle loop and
  on admissions. TTFT never waits for SSD I/O.
- **Eviction** on the 64 GiB persistent tier still uses size + last access: victim score
  `idle_ticks / size_MiB` (old small prefixes first because they are cheap to restore; large
  recent entries kept; protected shared / pinned / pending entries skipped).

### Measured (29,536-token prompt A, 4 disjoint agent-conversation replays)

| Metric | Pre-chain / old chain | Merged single-KV chain |
|---|---:|---:|
| A cold 29,536 TTFT | 16.64 s / 17.60 s | **13.64 s** |
| A L3 entry size | 1.45 GB (pre) / 3.87 GB (4 entries) | **1.45 GB KV + 0.038 GB chain states + 0.023 GB state ≈ 1.51 GB (1 entry, 3 chain boundaries)** |
| B=A[:20480]+4096 after restart | 11.01 s cold / 5.91 s chain | **5.73 s**, cached 16,384, `chain=true`, L3 read 805 MB, hit 335 ms |
| A+B total storage | ~5.07 GB (old chain) | **2.6 GB** |
| Host RAM prefix overhead | 48 GiB + 24 GiB tmpfs | **48 GiB only** |

`chain_boundaries` in `/v1/1cat/status` counts state-only boundaries; if a boundary hash is
already an endpoint entry (common for short fork points), the endpoint entry serves it directly.

Production validation: two DSH agents 34.81 s (`rcA=rcB=0`, outputs `95`/`18000`), 7 async
entries / 1.47 GiB written, no errors; memory dropped to 58 GiB used / 67 GiB available
(previously 80 GiB used / 45 GiB available), swap 1 GiB, GPU 31,940 MiB used / 555 MiB free.

### 2026-12-29 — 发布 `v2.1.0-hy41.1` 与 main 文档刷新
- 最新源码提交并 fast-forward 到 `main`；发布 tag `v2.1.0-hy41.1`（源码提交 `b3fda54`），
  发布说明与 thin SM70 发布包已归档到项目 Release（包内仅二进制/许可/说明，不含模型权重）。
- 文档刷新：`README.md`、`AGENTS.md`、`deploy/1catrt/README.md` 更新为合并前缀池/单 KV 链式
  L3/异步直写/自适应 MTP/2 并发/512K 生产配置；新增 `RELEASE-hy41.md` 发布说明。
- 文档脱敏：移除内部主机地址、个人路径、内部仓库 URL、模型/缓存绝对路径与凭证引用；部署
  路径统一使用 `<repo-root>`、`<model-root>`、`<cache-root>` 或环境变量占位。
- 测试与验证沿用 `v2.1.0-hy41.1`：`onecat-kv` L3 18、`onecat-engine` L3 3、`onecat-models`
  Hy41 26、`onecat-serve` 407；生产镜像 `1catrt-hy41:2.1.0` 健康，双 DSH agent 34.81 s。
- 说明：历史提交/未改动文档中可能仍保留旧主机路径；若仓库将对外公开，需另行做全量与历史
  清理（含部署脚本默认路径与历史日志）。
