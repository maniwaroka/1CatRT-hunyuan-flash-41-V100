#!/usr/bin/env bash
# Launch the 1CatRT Hy4.1-flash service (4x V100, SM70) in Docker.
#
# Environment:
#   MODEL_ROOT        model root directory (default: /models)
#   MODEL             Hy4.1 hybrid pack directory (default: $MODEL_ROOT/hy41-flash/hybrid)
#   PACK              .1cw pack created by `onecat pack` (default: $MODEL_ROOT/hy41-flash/pack-tp4-full)
#   L3_DIR            persistent SSD prefix-cache directory (default: $MODEL_ROOT/hy41-flash/l3-cache)
#   IMAGE             Docker image (default: 1catrt-hy41:2.1.0)
#   PORT              host HTTP port (default: 18000)
#   MAX_CONTEXT       context length (default: 524288 = 512K)
#   PREFILL_CHUNK     requested prefill chunk; planner clamps to 2048 at 512K
#   HICACHE_GB        pinned host KV RAM budget in GiB (default: 24)
#   L3_GB             SSD L3 budget in GiB (default: 64)
#   KV_CODEC          fp16 | fp8 | hq8 (default: fp16)
#   MTP_STEPS         speculative draft width (default: 7)
#   CPUSET_MEMS       optional NUMA node id for host memory (empty disables)
#   EXTRA_SERVE_ARGS  extra `onecat serve` flags (e.g. --hy41-hot-blocks 3690)
set -euo pipefail

IMAGE=${IMAGE:-1catrt-hy41:2.1.0}
NAME=${NAME:-hy41-service}
PORT=${PORT:-18000}
MODEL_ROOT=${MODEL_ROOT:-/models}
MODEL=${MODEL:-$MODEL_ROOT/hy41-flash/hybrid}
PACK=${PACK:-$MODEL_ROOT/hy41-flash/pack-tp4-full}
MAX_CONTEXT=${MAX_CONTEXT:-524288}
HICACHE_GB=${HICACHE_GB:-24}
L3_GB=${L3_GB:-64}
L3_DIR=${L3_DIR:-$MODEL_ROOT/hy41-flash/l3-cache}
MTP_STEPS=${MTP_STEPS:-7}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192}
KV_CODEC=${KV_CODEC:-fp16}
HY41_HOT_BLOCKS=${HY41_HOT_BLOCKS:-3690}
HY41_HOT_RESERVE_GB=${HY41_HOT_RESERVE_GB:-2.0}
EXTRA_SERVE_ARGS=${EXTRA_SERVE_ARGS:-}
CPUSET_MEMS=${CPUSET_MEMS:-}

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
  "$IMAGE" serve \
    --model "$MODEL" --pack-dir "$PACK" \
    --tp 4 --pp 1 --max-context "$MAX_CONTEXT" --max-concurrency 1 \
    --prefill-chunk "$PREFILL_CHUNK" --kv-codec "$KV_CODEC" --mtp-steps "$MTP_STEPS" \
    --hy41-hot-blocks "$HY41_HOT_BLOCKS" --hy41-hot-reserve-gb "$HY41_HOT_RESERVE_GB" \
    --hicache-gb "$HICACHE_GB" --l3-nvme-gb "$L3_GB" --l3-nvme-dir "$L3_DIR" \
    --no-cudagraph --no-strict --host 0.0.0.0 --port 18000 $EXTRA_SERVE_ARGS
