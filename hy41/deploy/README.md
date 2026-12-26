# Deployment — Hy4.1-flash on 1CatRT (Docker)

## Build the service image

```bash
# Build 1CatRT + SM70 library first (see hy41/docs/USAGE.md)
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 16
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

mkdir -p /tmp/hy41-image
cp build/cpp/lib1cat_sm70.so crates/target/release/onecat /tmp/hy41-image/
docker build -f hy41/deploy/Dockerfile.hy41 -t 1catrt-hy41:2.1.0 /tmp/hy41-image
```

`Dockerfile.hy41` defaults to `nvidia/cuda:12.8.1-runtime-ubuntu24.04`; override with
`--build-arg BASE_IMAGE=<your CUDA 12.8 runtime image>`. The entrypoint enforces
`ulimit -c 0` and runs `/opt/hy41/onecat`.

## Launch (512K production recipe)

Place the hybrid pack and `.1cw` pack under a model root (default `/models`):

```text
/models/hy41-flash/hybrid/             # quantized hybrid pack (160 GB)
/models/hy41-flash/pack-tp4-full/      # .1cw TP4 pack from `onecat pack`
/models/hy41-flash/l3-cache/           # SSD L3 cache (created on launch)
```

```bash
MODEL_ROOT=/models IMAGE=1catrt-hy41:2.1.0 bash hy41/deploy/run_hy41_service.sh
```

Defaults:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_CONTEXT` | 524288 | 512K context |
| `PREFILL_CHUNK` | 8192 (planner resolves 2048 at 512K) | prefill chunk request |
| `KV_CODEC` | fp16 | `fp16` / `fp8` / `hq8` Host-KV & L3 precision |
| `HICACHE_GB` | 24 | pinned host KV RAM budget (shared TP4 dedup slab) |
| `L3_GB` / `L3_DIR` | 64 / `$MODEL_ROOT/hy41-flash/l3-cache` | SSD L3 cache |
| `MTP_STEPS` | 7 | DFly 2.1 draft steps |
| `HY41_HOT_BLOCKS` / `HY41_HOT_RESERVE_GB` | 3690 / 2.0 | dynamic free-VRAM hot-KV pool request + reserve |
| `CPUSET_MEMS` | empty | optional NUMA node pin for host allocations |
| `EXTRA_SERVE_ARGS` | empty | extra `onecat serve` flags |

Check health: `curl -s http://127.0.0.1:18000/health`. The 512K profile starts in ~43.5 s
on 4× V100 and reports capacity 532,608 tokens (FP16) with runtime hot pool 2932 blocks /
46,912 tokens.

## Optional DSH provider

Append `dsh-provider.patch.yml` to your DeepSeek Harness web profile's `cordis.patch.yml`
(or pass it with `--patch`). It registers provider `hy41-local` / model `hybrid` at
`http://127.0.0.1:18000/v1`, context 524288, text+image, 1 h idle timeout. Set
`HY41_API_KEY` to any non-empty placeholder; the local server accepts any key.

## Notes

- Use `KV_CODEC=fp8` or `hq8` only with `HICACHE_GB > 0`; see `hy41/docs/PRECISION.md`.
- Switching codecs: use a fresh `L3_DIR` or let the engine skip entries with a mismatched
  fingerprint.
- For direct non-Docker serving, see `hy41/docs/USAGE.md`.
