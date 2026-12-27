# Performance — 4× Tesla V100-32GB (SM70)

<img src="assets/performance.svg" alt="Prefill and MTP7 decode throughput, baseline vs optimized" width="100%">

## 1. Test configuration

- Hardware: 4× NVIDIA Tesla V100-SXM3-32GB (SM70), PCIe (no NVLink), 80-thread host CPU,
  125 GiB RAM. Benchmark ran on the same host with consistent NUMA placement (the original
  host has GPUs 1–3 on NUMA node 1; pinning host allocations stabilizes all-reduce).
- Model: Hy4.1-flash hybrid pack (NVFP4 experts, HQ8-32M dense, int8 Engram, BF16/F32
  rest), full 4-GPU TP4 pack including vision and DFly 2.1 drafter.
- Precision/serving: FP16 KV (lossless default), MTP7, `--no-cudagraph --no-strict`,
  `--max-concurrency 1`, cold prefix for each tier, 64 decode steps per tier.
- Final config: requested `--prefill-chunk 8192`, `--hy41-hot-blocks 3690`
  (free-VRAM runtime resolution), `--hicache-gb 24`, 100K max context.
- Baseline config: saved pre-optimization 1CatRT+Hy4.1 binary, `--prefill-chunk 4096`,
  `--hy41-hot-blocks 3072`, same host/affinity/pack/GPU.

## 2. Full results

| prefill tokens | baseline ms / tok/s | final ms / tok/s | speed-up |
|---:|---:|---:|---:|
| 2,048 | 672.39 / 3,045.9 | 679.72 / 3,013.0 | −1.1% (noise; indexer tile not exercised) |
| 4,096 | 1,317.60 / 3,108.7 | 1,329.20 / 3,081.6 | −0.9% (noise) |
| 8,192 | 2,611.06 / 3,137.4 | 2,538.20 / **3,227.5** | +2.9% |
| 16,384 | 5,475.53 / 2,992.2 | 5,235.16 / **3,129.6** | +4.6% |
| 32,768 | 12,592.49 / 2,602.2 | 11,844.86 / **2,766.4** | +6.3% |
| 100,000 | 44,397.11 / 2,252.4 | 39,771.54 / **2,514.4** | **+11.6%** |

| decode (MTP7) | baseline TPOT / tok/s | final TPOT / tok/s | speed-up |
|---:|---:|---:|---:|
| 2,048 | 8.85 ms / 113.0 | **8.53 ms / 117.2** | +3.7% |
| 4,096 | 8.90 ms / 112.3 | **8.74 ms / 114.4** | +1.9% |
| 8,192 | 8.47 ms / 118.0 | **8.28 ms / 120.7** | +2.3% |
| 16,384 | 9.82 ms / 101.9 | **9.34 ms / 107.0** | +5.0% |
| 32,768 | 10.45 ms / 95.7 | **9.65 ms / 103.7** | +8.4% |
| 100,000 | 13.48 ms / 74.2 | **11.25 ms / 88.9** | **+19.8%** |

All tiers meet the target of prefill ≥2,500 tok/s and MTP7 decode ≥80 tok/s. The 100K
prefill margin is thin (~+0.6%); other tiers are ≥2,766 tok/s. At 2K/4K the indexer tiling
does not exercise long context, so final is within run-to-run noise of baseline. Results
show some variance (100K prefill ≈2,514–2,518 tok/s, 100K decode ≈83–89 tok/s across
repeat runs).

## 3. Long-context, prefix cache, and L3

**Verified 512K production recipe (FP16 Host-KV 24 GiB, L3 64 GiB):**
- `/health` ready in **43.5 s**, `effective_max_context=524288`, `capacity_tokens=532608`
  (33,288 blocks), runtime `prefill_chunk=2048`, `hot-KV=2932 blocks / 46,912 tokens`.
- L3 512K entry ≈**25.77 GB** (fits in 64 GiB budget).
- Short request and model smoke pass; full 512K-token prompt prefill latency is **not**
  benchmarked (prefill work grows superlinearly; 100K already takes ~40 s).

**100K behavior (final build):**
- Packed benchmark cold prefill: **39.77 s / 2,514 tok/s**; packed benchmark 100K MTP7
  decode: **11.25 ms/token / 88.9 tok/s**.
- HTTP service cold request: 48.83 s (includes cold Engram/page-cache work); repeat with
  in-process prefix cache: **1.15 s** (cached 99,984 tokens), stream TTFT 0.86 s / TPOT
  18.21 ms on repeat.
- L3 restart (cold page cache) cached 99,984 tokens: 100K request ready in **9.04 s**
  (prefix restore + remaining work); warm page cache earlier measured ~4.3 s.
- 100K needle d10/d50/d90 all recall `47-ALPHA-19` and repeat exactly.

**Prefix snapshots:** per-DSA-layer IndexPool state is saved to host RAM with a reusable
slot and a validated incremental rolling update (compare the trailing 4 pooled rows per
layer on device, then append only new pools). This reduced 100K decode TPOT from 13.48 ms
to 11.25 ms.

## 4. Key optimizations in this fork

### 4.1 Tiled all-head IndexPool scoring + fused epilogue
The old prefill path ran 16 per-head GEMMs into a scratch tensor, then 16 score-accumulation
passes that each read/wrote the full `[T, max_pools]` FP32 score matrix, then selection.
The new path tiles queries (`tile_rows = clamp(t_cap/16, 1, 256)`), runs **one all-head
GEMM** per tile, applies the fused FP32 score epilogue (same head 0..15 order), and selects
for those rows immediately:
- `d_idx_scores`: 419 MB → 26 MB at 4096-token chunk; removes `d_idx_head` and
  `d_idx_tmp_fused`; frees ~406 MB VRAM.
- Bounds indexer scratch at large contexts, enabling chunk 8192 and a larger hot KV pool.
- Math order unchanged; verified against baseline tokens/logprobs.

### 4.2 Incremental prefix snapshot saving
Decode-frontier snapshots were a major p95 latency spike at 100K because each save copied
the entire ~77 MB IndexPool state (every 64 tokens). The fork reuses slot host buffers,
copies directly into final slices, and validates/appends incrementally on a slot that
already holds a tail-free snapshot; only the first snapshot for a new slot is full-size.

### 4.3 MTP0 long-context segmented prefill fix
Segmented DSA prefill was previously gated on `q_len > 8`; with `--mtp-steps 0` a
2..8-token long-context prefill could hit the dense path and fail with
`key count 100008 out of capacity 65536`. Gate is now `q_len > 1` (MTP7 behavior
unchanged). This fixed the MTP0 100K prefix-extension/needle engine crash.

### 4.4 Dynamic free-VRAM GPU hot-KV pool
The planner sets an upper bound; at startup the runtime sizes the FP16 hot pool from actual
free VRAM after all buffers with a 2 GiB reserve (floor 768 blocks). At 512K/chunk2048 it
resolves to 2932 blocks (46,912 tokens); at 1024-token context it resolves larger.

### 4.5 Serving machinery (inherited + adapted from 1CatRT)
- TP4 shared pinned Host-KV slab (dedup) and L3 replica dedup (one KV + state file per entry).
- Segmented DSA prefill caps attention scratch at 65,536 keys (~0.62 GiB) instead of scaling
  with max context; planner caps prefill chunks to keep indexer scratch bounded
  (100K→4096, 512K→2048, 1M→1024).
- QPN2 NVFP4 expert prepack, tiled WMMA prefill attention, split-K decode attention, HQ8
  native dense GEMM, MTP7 union-sparse verify, K2 fused small-T indexer, hot-tail mirror.
- IndexPool prefix snapshots + persistent SSD L3 cache.

## 5. Reproducing

```bash
onecat bench --model models/hy41-flash/hybrid \
  --pack-dir models/hy41-flash/pack-tp4-full --tp 4 --pp 1 \
  --max-context 102400 --max-concurrency 1 \
  --prefill-chunk 8192 --kv-codec fp16 --hicache-gb 24 --l3-nvme-gb 0 \
  --mtp-steps 7 --no-cudagraph --no-strict \
  --hy41-hot-blocks 3690 --hy41-hot-reserve-gb 2.0 \
  --prefill-lens 2048,4096,8192,16384,32768,100000 \
  --decode-steps 64 --spec-gpu-timing --no-spec-dynamic --prefix-mode cold
```

For a multi-NUMA host, align host allocations with the GPUs' NUMA node using
`--cpuset-mems` (e.g. the node holding 3 of 4 GPUs) to reduce all-reduce variance. Results
above used that alignment for both baseline and final.

## Persistent shared-prefix cache (multi-tail branch protection)

New conversations often reuse a large identical prefix (for example, a system prompt + tool
schemas) while differing tails diverge. The engine detects **true multi-tail branch boundaries**
from the RadixTree at admission (`detect_shared_branch_boundaries`; divergence inside an existing
edge, a node with ≥2 children, or a new child beside existing children; linear leaf continuations
are excluded). The boundary checkpoint is persisted in L3 and protected from LRU eviction:

- L3 keeps one protected shared-prefix entry for the root-most multi-tail branch boundary
  after it is observed at least twice (avoiding one-off/per-turn checkpoint churn), pinned in
  index and recorded in `l3-cache/shared_prefix.bin` (magic `HY41SP01` + u64 LE hash), loaded
  and pinned on restart before capacity enforcement.
- Active L3 restore entries are pinned from admission until their restore step commits/aborts,
  so same-step save reservations cannot LRU-evict the files the workers are about to read even
  under tight L3 budgets. A replaced protected entry still pinned is demoted/delayed and deleted
  on its last unpin.
- L1 Endpoint eviction prefers non-fork snapshots (`is_fork` split checkpoints are retained).
- Promoting a new shared prefix (e.g., when tools/system prompt changes) removes the previous
  protected L3 entry and its on-disk directory and rewrites the manifest automatically.
- Admission compares the longest L3 candidate with L2/L1 state boundaries and uses the deeper
  shared-prefix checkpoint when available. Warm large prompts with a short uncached tail skip
  ordinary Endpoint L3 exports on the first-token critical path (shared-prefix candidates are
  always saved). With an exact 27,145-token DSH new-session prompt, the promoted shared
  25,728-token prefix gives 0.79 s warm TTFT and 2.59 s on the first request after restart
  (L3 SSD hit); the first-ever cold 27K prompt still costs ~20 s of full prefill.
- Measured: 29.5K-token DSH first message (115 tools, 25,712-token shared prefix) went from
  16–28 s cold TTFT to **3.91–4.05 s** warm and **6.11–6.15 s** on first request after restart
  (L3 SSD restore of 25,712 tokens); the 33.3K-token image variant is **13.31 s** and no longer
  crashes. A 640-token shared prefix synthetic test persisted across restart and automatically
  evicted the old prefix on change.
