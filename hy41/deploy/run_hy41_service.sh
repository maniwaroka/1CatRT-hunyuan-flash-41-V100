#!/usr/bin/env bash
# Launch the 1CatRT 2.1.0 Hy4.1-flash full-feature service on 4xV100 (SM70).
# Defaults: merged RAM prefix pool + single 64 GiB SSD chain L3:
#  - in-memory prefix pool = 48 GiB pinned Host-KV (authoritative pages, interleaved across
#    NUMA nodes by default) + 128 host IndexPool state slots + GPU hot KV pool;
#    no separate RAM L3 tmpfs.
#  - persistent L3 = one SSD directory (L3_DIR): one KV copy per prompt (kv.r0.bin) plus
#    state-only chain snapshots (chain.bin / chain_states.bin), async direct SSD writes.
# GPU hot pool 5600 blocks (89.6K tokens), 512K context, concurrency 2, FP16 KV, MTP7 adaptive,
# vision enabled. Override MODEL_ROOT, MODEL, PACK, L3_DIR, MAX_CONTEXT, MAX_CONCURRENCY,
# HICACHE_GB, L3_GB, HY41_PREFIX_SLOTS, KV_CODEC, ONECAT_VISION, EXTRA_SERVE_ARGS as needed.
set -euo pipefail
IMAGE=${IMAGE:-1catrt-hy41:2.1.0}
NAME=${NAME:-hy41-service}
PORT=${PORT:-18000}
MODEL_ROOT=${MODEL_ROOT:-/models}
MODEL=${MODEL:-$MODEL_ROOT/hy41-flash/hybrid}
PACK=${PACK:-$MODEL_ROOT/hy41-flash/1catrt/pack-tp4-full}
MAX_CONTEXT=${MAX_CONTEXT:-524288}
MAX_CONCURRENCY=${MAX_CONCURRENCY:-2}
HICACHE_GB=${HICACHE_GB:-48}
L3_GB=${L3_GB:-64}
MTP_STEPS=${MTP_STEPS:-7}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192}
KV_CODEC=${KV_CODEC:-fp16}
HY41_PREFIX_SLOTS=${HY41_PREFIX_SLOTS:-128}
# L3 entries are codec/geometry fingerprinted; never mix fp16/fp8/hq8 in one directory.
# An explicit L3_DIR always wins.
if [ -z "${L3_DIR:-}" ]; then
  if [ "$KV_CODEC" = "fp16" ]; then
    L3_DIR="$MODEL_ROOT/hy41-flash/1catrt/l3-cache"
  else
    L3_DIR="$MODEL_ROOT/hy41-flash/1catrt/l3-cache-${KV_CODEC}"
  fi
fi
# GPU-resident FP16 KV hot pool: 5600 blocks = 89,600 tokens (~4.14 GiB/GPU),
# leaving ~0.6 GiB free with a 0.5 GiB reserve after weights/scratch.
# Roll back with HY41_HOT_BLOCKS=3690 HY41_HOT_RESERVE_GB=2.0.
HY41_HOT_BLOCKS=${HY41_HOT_BLOCKS:-5600}
HY41_HOT_RESERVE_GB=${HY41_HOT_RESERVE_GB:-0.5}
EXTRA_SERVE_ARGS=${EXTRA_SERVE_ARGS:-}
CPUSET_MEMS=${CPUSET_MEMS:-}
ONECAT_DISABLE_NVLINK=${ONECAT_DISABLE_NVLINK:-1}
ONECAT_VISION=${ONECAT_VISION:-1}
mkdir -p "$L3_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
MEM_OPTS=()
if [ -n "$CPUSET_MEMS" ] && [ -d "/sys/devices/system/node/node${CPUSET_MEMS}" ]; then
  MEM_OPTS=(--cpuset-mems "$CPUSET_MEMS")
fi
exec docker run -d --name "$NAME" --ulimit core=0 --gpus all --ipc=host \
  "${MEM_OPTS[@]}" \
  -p "0.0.0.0:${PORT}:18000" \
  -v "${MODEL_ROOT}:${MODEL_ROOT}:ro" \
  -v "${L3_DIR}:${L3_DIR}:rw" \
  -e ONECAT_DISABLE_NVLINK="$ONECAT_DISABLE_NVLINK" \
  -e ONECAT_VISION="$ONECAT_VISION" \
  -e HY41_PREFIX_SLOTS="$HY41_PREFIX_SLOTS" \
  "$IMAGE" serve \
    --model "$MODEL" --pack-dir "$PACK" \
    --tp 4 --pp 1 --max-context "$MAX_CONTEXT" --max-concurrency "$MAX_CONCURRENCY" \
    --prefill-chunk "$PREFILL_CHUNK" --kv-codec "$KV_CODEC" --mtp-steps "$MTP_STEPS" \
    --hy41-hot-blocks "$HY41_HOT_BLOCKS" --hy41-hot-reserve-gb "$HY41_HOT_RESERVE_GB" \
    --hicache-gb "$HICACHE_GB" --l3-nvme-gb "$L3_GB" --l3-nvme-dir "$L3_DIR" \
    --no-cudagraph --no-strict --host 0.0.0.0 --port 18000 $EXTRA_SERVE_ARGS
