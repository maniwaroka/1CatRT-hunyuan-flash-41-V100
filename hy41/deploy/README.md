# 1CatRT 2.1.0 — Hy4.1-flash SM70 deployment

Current service: **`hy41-service`**, image **`1catrt-hy41:2.1.0`**, source release
**`v2.1.0-hy41.1`** (see [`RELEASE-hy41.md`](../../RELEASE-hy41.1.md)).

Target hardware: 4× V100-SXM3-32GB (SM70). Model weights and packs are mounted from the
host and are not stored in this repository. All paths below are placeholders; provide the
real locations through environment variables on the deployment host.

## Current production defaults

`run_hy41_service.sh` defaults:

| Variable | Default | Notes |
|---|---|---|
| `IMAGE` | `1catrt-hy41:2.1.0` | Built from `Dockerfile.hy41` with release `onecat` + `lib1cat_sm70.so` |
| `NAME` / `PORT` | `hy41-service` / `18000` | Container name and published port |
| `MODEL` | host model dir | Hy4.1 hybrid pack directory (`<model-root>/hy41-flash/hybrid`) |
| `PACK` | host pack dir | Full TP4 pack (`<model-root>/hy41-flash/1catrt/pack-tp4-full`) |
| `MAX_CONTEXT` | `524288` | 512K context |
| `MAX_CONCURRENCY` | `2` | 1P1D/2P; extra requests queue with SSE waiting chunks |
| `HICACHE_GB` | `48` | Pinned Host-KV: 66,576 blocks / 1,065,216 tokens (interleaved NUMA) |
| `HY41_PREFIX_SLOTS` | `128` | Host IndexPool state snapshot slots |
| `L3_GB` | `64` | Single persistent SSD L3 capacity |
| `L3_DIR` | `<cache-root>/hy41-l3-cache` | Single SSD L3 root; codec-specific dirs for non-FP16 |
| `MTP_STEPS` | `7` | Adaptive Hy4.1 MTP width (1..7) |
| `PREFILL_CHUNK` | `8192` | Scheduler may resolve 2048 at 512K |
| `KV_CODEC` | `fp16` | Production FP16; `fp8`/`hq8` evaluated, not default |
| `HY41_HOT_BLOCKS` / `HY41_HOT_RESERVE_GB` | `5600` / `0.5` | GPU hot KV (89,600 tokens); ~4.14 GiB/GPU |
| `ONECAT_VISION` | `1` | `0` drops replicated ViT weights (~0.93 GiB/GPU) |
| `CPUSET_MEMS` | empty | Leave empty to interleave Host-KV across both NUMA nodes; set `1` to bind node 1 |

## Prefix architecture

### In-memory prefix pool (no RAM L3 tmpfs)
- **Host-KV 48 GiB**: authoritative pinned pages, written on every scatter and on fast-path
  L3 restores. Acts as the memory prefix pool for overflow/prefix tokens.
- **128 host IndexPool state slots**: prefix state snapshots for checkpoints/restores.
- **GPU hot KV pool**: 5,600 FP16 blocks (89,600 tokens) covering agent contexts below ~83K.
- There is no separate `/dev/shm` L3 tier; old RAM-L3 tmpfs directories are obsolete.

### Persistent SSD L3 (64 GiB, `L3_DIR`)
- **One entry per prompt**: `kv.r0.bin` stores the full KV prefix once; `state.r0.bin` stores
  the endpoint IndexPool state.
- **State-only chain checkpoints**: `chain.bin` + `chain_states.bin` store snapshots for
  periodic (~8K, adaptive up to 16/prompt) and fork/shared boundaries. Each record carries
  `{hash, token_count, n_blocks, state_offset/len/hash, kv_prefix_checksum}`.
- **Direct reads**: an endpoint or chain-boundary hit validates only the bytes it needs
  (chain hit: KV prefix + state slice) and loads directly from SSD into Host-KV/GPU.
- **Async direct writes**: rank workers copy authoritative Host pages/state into owned
  buffers (pinned memcpy, no GPU export); a background thread writes SSD and atomically
  publishes `sum.r0`; the scheduler commits ready entries from idle/admission. TTFT never
  waits for SSD I/O.
- **Eviction**: `score = idle_ticks / size_MiB` — old small prefixes (cheap to restore) go
  first; large recent prefixes stay; shared-prefix, in-flight pinned, and pending entries are
  protected.
- **Status/metrics**: `/v1/1cat/status` exposes `prefix_cache.l3` with `entries`,
  `bytes_used`, `max_bytes`, `hits`, `misses`, `validate_failures`, `writes`, `write_bytes`,
  `read_bytes`, `evictions`, `last_hit_ms`, `chain_boundaries`. Hits log
  `L3 prefix hit hash=... entry_hash=... cached_tokens=... state_bytes=... chain=true|false`.

## Build and deploy

Build release artifacts in the project build container (paths are placeholders):

```bash
REPO=<repo-root>
MODEL_ROOT=<model-root>
# cargo build in the build container; then build the service image from a Docker context
# containing release/onecat and cpp/lib1cat_sm70.so (see Dockerfile.hy41).
docker build -f deploy/1catrt/Dockerfile.hy41 -t 1catrt-hy41:2.1.0 <docker-context>
```

Start the service:

```bash
cd "$REPO"
MODEL="$MODEL_ROOT/hy41-flash/hybrid" \
PACK="$MODEL_ROOT/hy41-flash/1catrt/pack-tp4-full" \
L3_DIR="<cache-root>/hy41-l3-cache" \
bash deploy/1catrt/run_hy41_service.sh
```

Verify:

```bash
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/v1/1cat/status
```

`run_hy41_service.sh` mounts the host model root and passes library/model paths derived from
`MODEL`, `PACK`, and `L3_DIR`; adjust the host mount defaults for other environments. `EXTRA_SERVE_ARGS`, `KV_CODEC`, `MAX_CONTEXT`, `HICACHE_GB`, `L3_GB`, `MTP_STEPS`,
`HY41_HOT_BLOCKS`, `HY41_HOT_RESERVE_GB`, `ONECAT_VISION`, and `CPUSET_MEMS` are all
overridable from the environment.

## Validation (release `v2.1.0-hy41.1`)

- **Prompt A (29,536 tokens, cold)**: TTFT **13.64 s**; one L3 entry, **1.51 GB** (1.43 GB
  KV + 37.7 MB chain states + 22.7 MB endpoint state), 3 chain boundaries.
- **Prompt B = A[:20480] + 4096 new tokens, after restart**: chain hit at 16,384 tokens
  (`chain=true`, 805 MB SSD read, 335 ms hit), TTFT **5.73 s** (cold 11.01 s).
- **A+B L3 footprint**: **2.6 GB** (previous multi-entry chain layout ~5.07 GB).
- **Production dual DSH agents**: **34.81 s** wall, both successful, no engine errors;
  7 async entries / 1.47 GiB written; status/health healthy.
- **Host memory**: ~57 GiB used / ~67 GiB available (previous RAM-L3 layout ~80/45 GiB);
  GPU 31,940 MiB used / 555 MiB free per card.
- **Tests**: `onecat-kv` L3 18, `onecat-engine` L3 3, `onecat-models` Hy41 26,
  `onecat-serve` 407 passed.

Detailed evidence and history: [`docs/plans/CONCURRENCY2_1catrt.md`](../docs/CONCURRENCY2_1catrt.md).

## Upgrade / rollback

- **Upgrading from RAM-L3/mirror builds**: stop the service, remove old `/dev/shm` L3
  directories and old mirror directories, and point `L3_DIR` at a single SSD directory
  (`L3_GB=64`). Old caches are disposable. Endpoint v2 entries remain readable; new chain
  entries use `chain.bin`/`chain_states.bin`.
- **Rollback**: run the previous image and point `L3_DIR` at a fresh directory (or a backup
  from that build). Do not reuse a new-layout L3 directory with the old RAM-L3/mirror build.
- Model packs and weights stay external; no repository change is needed to roll back the
  service image.
