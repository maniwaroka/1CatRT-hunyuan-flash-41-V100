# Usage Guide — Hy4.1-flash on 1CatRT (SM70)

This guide builds, quantizes, packs, and serves **Tencent-Hunyuan/Hy4.1-flash** with this
1CatRT fork on 4× Tesla V100-32GB (SM70). All paths below are generic examples; use any
directories you like.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 4× NVIDIA Tesla V100-SXM3-32GB (SM70), PCIe is sufficient (no NVLink required) |
| Host RAM | ≥ 125 GiB recommended; default service reserves 24 GiB pinned Host-KV (+64 GiB SSD L3) |
| Disk | BF16 source ≈441 GB + quant work/hybrid ≈300–500 GB + `.1cw` pack ≈90–100 GB |
| OS / driver | Linux x86_64, NVIDIA driver for CUDA 12.8 |
| Build | CUDA Toolkit 12.8, CMake ≥3.20, Ninja, GCC with C++20, Rust 1.95.0 (pinned in `rust-toolchain.toml`) |
| Quantization | Python 3.10+ with NumPy; optional `aria2c` for faster downloading |
| Serving | Docker with NVIDIA Container Toolkit, or run `onecat` directly |

The runtime avoids Python/PyTorch/vLLM; Python is only used offline for weight quantization.

## 2. Build from source

```bash
cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 16

export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
export PATH="$PWD/crates/target/release:$PATH"   # onecat binary
onecat doctor
```

`onecat doctor --json` should report 4 SM70 GPUs, ABI 20400, and `healthy: true`.

## 3. Quantize Hy4.1-flash (dedicated mixed-precision pack)

The quantization toolkit lives in [`hy41/quant/`](../quant/). It produces a self-contained
**160.1 GB hybrid pack** from the **440.5 GB BF16** ModelScope checkpoint.

### 3.1 Download the BF16 source

```bash
mkdir -p models/hy41-flash
python3 hy41/quant/download_hy41.py \
  --dest models/hy41-flash/bf16 \
  --jobs 4
```

The downloader is sequential/resumable, verifies SHA-256 from the ModelScope listing, and
moves verified files into place atomically. (`hy41/quant/metadata/files_modelscope.json`
contains the file list and hashes.) If you already have the checkpoint, place the files in
`models/hy41-flash/bf16/` and verify hashes yourself.

### 3.2 Run the quantization pipeline

```bash
cd hy41/quant

# 1) Routed experts (41 layers × 512 experts; gate/up/down NVFP4)
python3 quantize_experts.py \
  --bf16-dir ../../models/hy41-flash/bf16 \
  --manifest metadata/tensor_manifest.json \
  --listing metadata/files_modelscope.json \
  --out ../../models/hy41-flash/work/experts.nvfp4.bin

# 2) Dense projections (517 tensors; HQ8-32M, HQ8PACK1)
python3 quantize_dense.py \
  --bf16-dir ../../models/hy41-flash/bf16 \
  --manifest metadata/tensor_manifest.json \
  --listing metadata/files_modelscope.json \
  --out ../../models/hy41-flash/work/dense.hq8 \
  --pack-manifest ../../models/hy41-flash/work/dense_hq8_manifest.json \
  --metrics ../../models/hy41-flash/work/dense_hq8_metrics.json

# 3) Engram tables (layers 1/11/21/31; per-row int8 + f32 scale)
python3 quantize_engram.py \
  --bf16-dir ../../models/hy41-flash/bf16 \
  --manifest metadata/tensor_manifest.json \
  --listing metadata/files_modelscope.json \
  --out ../../models/hy41-flash/work/engram.int8.bin

# 4) Remaining tensors (router, embeddings, vision, DFly, norms; BF16/F32)
python3 build_rest.py \
  --bf16-dir ../../models/hy41-flash/bf16 \
  --out ../../models/hy41-flash/work/rest.safetensors

# 5) Assemble the final hybrid pack
HY41_MODEL_ROOT=../../models/hy41-flash python3 build_hybrid_dir.py
```

The workspace defaults in each script are relative (`models/hy41-flash/...` when run from
the repository root); pass explicit `--bf16-dir`/`--out` arguments when running from
another directory. The scripts are parallelizable and resumable; see
[Quantization](QUANTIZATION.md) for format details and measured quality.

Expected output directory (`models/hy41-flash/hybrid/`): `config.json`,
`generation_config.json`, tokenizer/template files, and the four pack files plus manifests.
Total ≈ **160.09 GB** (36.34% of BF16, −63.66%).

### 3.3 Convert the hybrid pack to a `.1cw` TP4 pack

```bash
onecat pack \
  --model models/hy41-flash/hybrid \
  --out models/hy41-flash/pack-tp4-full \
  --tp 4 --qpn2 --dense hq8 --include-dfly
```

- `--dense hq8` (default) stores the 517 dense projections natively in HQ8-32M; use
  `--dense f16` only for debugging/fallback (larger VRAM and pack).
- `--qpn2` emits the prepacked expert layout used by the SM70 MoE kernels (default auto-pack
  also chooses QPN2; keep it explicit for offline packs).
- `--include-dfly` includes the DFly 2.1 drafter tensors for MTP7.
- The pack is roughly 90–100 GB on disk; first load may create a cache under
  `~/.cache/onecat/packs` if `--pack-dir` is not used.

## 4. Serve

### 4.1 Docker (recommended)

Build an image containing the compiled `onecat` binary and `lib1cat_sm70.so`:

```bash
mkdir -p /tmp/hy41-image
cp build/cpp/lib1cat_sm70.so crates/target/release/onecat /tmp/hy41-image/

docker build -f hy41/deploy/Dockerfile.hy41 -t 1catrt-hy41:2.1.0 /tmp/hy41-image
```

Place your hybrid and `.1cw` packs under a model root (default `/models`), then launch:

```bash
MODEL_ROOT=/models \
IMAGE=1catrt-hy41:2.1.0 \
bash hy41/deploy/run_hy41_service.sh
```

The default launch is the verified **512K production recipe**:

| Flag | Default | Notes |
|---|---|---|
| `--max-context` | **524288** | 512K; capacity is 532,608 tokens with 24 GiB Host-KV |
| `--prefill-chunk` | 8192 requested | planner resolves **2048** at 512K |
| `--kv-codec` | **fp16** | lossless default; `fp8` or `hq8` for 2× capacity |
| `--hicache-gb` | 24 | shared TP4 pinned Host-KV slab |
| `--l3-nvme-gb` | 64 | SSD L3 budget; 512K entry ≈25.8 GB FP16 |
| `--mtp-steps` | 7 | DFly 2.1 MTP7 |
| `--hy41-hot-blocks` | 3690 requested | runtime free-VRAM resolves **2932 blocks** at 512K/chunk2048 (2 GiB reserve) |
| `--hy41-hot-reserve-gb` | 2.0 | VRAM kept free |
| `--no-cudagraph --no-strict` | on | CUDA graphs are not used for Hy4.1 on SM70 |

Optional environment variables: `KV_CODEC=fp8|hq8|fp16`, `HICACHE_GB=24|48`,
`L3_GB=64`, `PORT=18000`, `CPUSET_MEMS=<numa node>` (optional; pin host allocations on a
dual-NUMA host for stable all-reduce throughput), `EXTRA_SERVE_ARGS`.

### 4.2 Direct `onecat serve`

```bash
export LD_LIBRARY_PATH="$PWD/build/cpp"
./crates/target/release/onecat serve \
  --model models/hy41-flash/hybrid \
  --pack-dir models/hy41-flash/pack-tp4-full \
  --tp 4 --pp 1 --max-context 524288 --max-concurrency 1 \
  --prefill-chunk 8192 --kv-codec fp16 --mtp-steps 7 \
  --hy41-hot-blocks 3690 --hy41-hot-reserve-gb 2.0 \
  --hicache-gb 24 --l3-nvme-gb 64 --l3-nvme-dir /models/hy41-flash/l3-cache \
  --no-cudagraph --no-strict --host 0.0.0.0 --port 18000
```

The service is ready when `GET /health` returns `{"status":"ok", ...}` (typically ~40–45 s for
512K with 4× V100; ~43.5 s measured).

### 4.3 API examples

```bash
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/v1/models

curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hybrid",
    "messages": [{"role": "user", "content": "In one sentence, what is the capital of France?"}],
    "max_tokens": 64,
    "temperature": 0,
    "reasoning_effort": "no_think"
  }'
```

- **Reasoning split**: `<think:opensource>…</think:opensource>` is returned as
  `reasoning_content`; `content` contains only the final answer (both streaming and
  non-streaming). `reasoning_effort` maps to `high` / `no_think`.
- **Tools**: native Hy4.1 `<tool_calls:opensource>…` output is parsed into OpenAI
  `tool_calls` (streaming `delta.tool_calls` too), with grammar/stop-mask support.
- **Images**: send an OpenAI-style `image_url` data URL (`image/png`, `image/jpeg`) in the
  user message. Vision uses ViT-27 + 3D MRoPE.
- **Status/metrics**: `GET /v1/1cat/status` (KV, throughput, MTP stats, cache, prefix
  state), `GET /v1/sm70/acceleration`, `GET /metrics` (Prometheus).
- **Streaming**: `"stream": true` with optional `stream_options: {"include_usage": true}`.

Response `usage` includes cached-prefix details and timing breakdowns (`queue_s`,
`prefill_s`, `decode_s`, `ttft_s`).

### 4.4 Optional: DeepSeek Harness (DSH) provider

Copy/append [`dsh-provider.patch.yml`](../deploy/dsh-provider.patch.yml) into your DSH web
profile's `cordis.patch.yml` (or pass it as an extra `--patch`). It registers provider
`hy41-local` and model `hybrid` with `contextWindow: 524288`, text+image input, and a
long prefill idle timeout. Set `HY41_API_KEY` to any non-empty placeholder; the local
1CatRT server does not require auth by default.

## 5. 512K and other contexts

- **512K (default)**: use the launch script as-is. Planner reports `prefill_chunk=2048`,
  `indexer_max_pools=131074`, capacity **532,608 tokens** (FP16 Host-KV 24 GiB), runtime hot
  pool **2932 blocks / 46,912 tokens** (chunk2048, 2 GiB reserve). Startup ~43.5 s.
- **Larger host budget / 1M**: `HICACHE_GB=48` with FP16 gives 66,576 blocks / 1,065,216
  tokens; FP8/HQ8 at 24 GiB also gives ~1,057,872–1,065,216 tokens. 1M starts with chunk
  auto-capped to 1024. See [Precision modes](PRECISION.md) for capacity/accuracy trade-offs.
- **L3 cache**: keep `L3_GB=64`; LRU evicts oldest entries. The cache is keyed by model/pack
  fingerprint; FP16/FP8/HQ8 entries are not mixed. Clearing the L3 directory only loses cache
  hits.
- **Long prompts**: use `stream: true` to monitor TTFT; for 512K prompts expect long prefill.

## 6. Verification

```bash
# Rust unit tests for the Hy4.1 model layer
cargo test --manifest-path crates/Cargo.toml --release --locked -p onecat-models --lib hy41_flash

# Selected kernel/ABI/prefix tests (after building build/cpp)
ctest --test-dir build/cpp --output-on-failure \
  -R 'test_abi_layout|test_hy41'

# Minimal live smoke
curl -s http://127.0.0.1:18000/v1/1cat/status | python3 -m json.tool | head -40
```

For accuracy/reliability protocols and measured results, see [Quality](QUALITY.md).
