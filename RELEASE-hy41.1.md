# Release `v2.1.0-hy41.1` — Hy4.1 Flash on 1CatRT 2.1.0

**Tag:** `v2.1.0-hy41.1` · **Source commit:** `b3fda54` · **Branch:** `main` (also
`feat/1catrt-hy41`) · **Date:** 2026-12-29

Production optimization release for the Hy4.1 hybrid-quantized model on **4×
V100-SXM3-32GB (SM70)**, built on **1CatRT 2.1.0**. Model weights and packs are not part of
the release archive.

## Highlights

### 1. Merged prefix pool, single-KV chain L3, direct async SSD
- Removed the 24 GiB RAM L3 tmpfs. The in-memory prefix pool is now only **Host-KV 48 GiB
  (authoritative pinned pages) + 128 IndexPool state slots + GPU hot pool**.
- **Single persistent L3 on SSD (64 GiB, `L3_DIR`)**, read directly on endpoint/chain hits:
  - One KV copy per prompt (`kv.r0.bin`).
  - State-only periodic/fork snapshots in `chain.bin` + `chain_states.bin`, each recording
    the KV-prefix checksum; chain hits load only the parent KV prefix and state slice.
  - 29,536-token prompt: **4 entries / 3.87 GB → 1 entry / 1.51 GB** (1.43 GB KV + 37.7 MB
    chain states + 22.7 MB endpoint state); A+B total **5.07 GB → 2.6 GB**.
- **Async direct SSD writes**: workers gather authoritative Host-KV pages/state via pinned
  memcpy (no GPU export); a background thread writes SSD and atomically publishes `sum.r0`;
  the scheduler commits from idle/admission. TTFT never waits for SSD I/O.
- **Eviction**: `score = idle_ticks / size_MiB` (old small prefixes first; shared/pinned
  protected).
- Host memory: **80 → 57 GiB used**, available **45 → 67 GiB**.

### 2. Measured
- 29,536-token prompt A cold TTFT: **17.60 s → 13.64 s** (pre-chain 16.64 s).
- Prompt B = A[:20480] + 4096 new tokens, after restart: hits 16,384 chain boundary
  (`chain=true`, 805 MB SSD read, 335 ms hit), TTFT **5.73 s** vs **11.01 s** cold.
- Production dual DSH agents: **34.81 s** wall, both successful, outputs `95` / `18000`,
  no errors; 7 async entries / 1.47 GiB written; GPU 31,940 MiB used / 555 MiB free.

### 3. Long-context and concurrency improvements
- Adaptive MTP width for Hy4.1: keeps `k=7` at high acceptance (~80K), converges mostly to
  `k=1` at 256K low acceptance (decode ~44–47 tok/s; 80K `k=7` ~105 tok/s).
- Parallel Engram preads; decode-frontier checkpoint throttling; 2-request concurrency
  (`1P1D`/`2P`) with per-sequence IndexPool banks; two-way DFly MTP in 2-parallel mode.
- GPU hot KV pool enlarged to 5,600 blocks (89.6K tokens), 512K host-KV capacity, vision
  enabled (`ONECAT_VISION=1`).
- HQ8 KV evaluated (9–12% single-stream 256K gain, but post-overflow drift/slower agents);
  production stays **FP16**.

## Validation
- Tests: `onecat-kv` L3 18 passed, `onecat-engine` L3 3 passed, `onecat-models` Hy41 26
  passed, `onecat-serve` 407 passed.
- Production validation on image `1catrt-hy41:2.1.0`: health OK, 66,576 KV blocks /
  1,065,216 tokens, 128 prefix slots, 64 GiB SSD L3, dual-agent end-to-end pass, no errors.

## Upgrade notes
- Clear old RAM L3 (`/dev/shm` tmpfs) and old L3 mirror directories before deploying. The
  current layout uses one SSD directory (`L3_DIR`, default `L3_GB=64`); old v2 endpoint
  entries remain readable, chain snapshots use `chain.bin`/`chain_states.bin`.
- Deployment: `deploy/1catrt/run_hy41_service.sh`; config defaults in
  [`deploy/1catrt/README.md`](hy41/deploy/README.md); full evidence in
  [`docs/plans/CONCURRENCY2_1catrt.md`](hy41/docs/CONCURRENCY2_1catrt.md).
- Release assets: thin SM70 tarball (`1catrt-2.1.0-linux-x86_64-sm70-thin.tar.gz`, requires
  CUDA 12 runtime on target), its SHA-256, and this release-notes file.
