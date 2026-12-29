<div align="center">

# Hy4.1-flash on 1CatRT — Volta Edition

**Native Hy4.1-flash inference on 4× Tesla V100 (SM70) with a custom 160 GB mixed-precision pack, 512K context, MTP7 speculative decoding, vision, and OpenAI-compatible serving.**

[![Fork of 1CatAI/1CatRT](https://img.shields.io/badge/fork-1CatAI%2F1CatRT-1a7f37?style=flat-square)](https://github.com/1CatAI/1CatRT)
[![Model](https://img.shields.io/badge/model-Tencent--Hunyuan%2FHy4.1--flash-7c3aed?style=flat-square)](https://github.com/Tencent-Hunyuan/Hy4.1-flash)
[![GPU](https://img.shields.io/badge/hardware-4%C3%97%20Tesla%20V100%2032GB-3d6b0b?style=flat-square&logo=nvidia&logoColor=white)](#benchmarks)
[![Context](https://img.shields.io/badge/context-512K%20tokens-0d9488?style=flat-square)](#long-context)
[![License](https://img.shields.io/badge/license-MITNC--1.0-b42318?style=flat-square)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Wiki](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki) · [Docs](hy41/docs/) · [Upstream 1CatRT](https://github.com/1CatAI/1CatRT)

</div>

> **What this fork adds:** a complete native integration of **Tencent-Hunyuan/Hy4.1-flash** into
> 1CatRT v2.1.0 for SM70 — a dedicated **hybrid-quantized model pack** (NVFP4 routed experts,
> HQ8-32M dense projections, int8 Engram, original-precision rest), **Hy4.1-specific precision modes**
> (FP16 / FP8 E4M3 / HQ8-like A Host-KV and SSD L3 cache), IndexPool sparse attention, iHC, Engram,
> vision (ViT + 3D MRoPE), DFly 2.1 MTP7, OpenAI-compatible reasoning/tool parsing, and a tuned
> **512K-context** deployment recipe.

> **Release `v2.1.0-hy41.1` (2026-12-29):** merged prefix pool (48 GiB pinned Host-KV + 128 host
> IndexPool state slots + GPU hot KV; no RAM L3 tmpfs) and a single 64 GiB SSD chain L3 (one KV copy
> per prompt plus state-only `chain.bin` / `chain_states.bin`, async direct SSD writes,
> `idle_ticks / size_MiB` eviction). 29,536-token cold TTFT **13.64 s**, chain-hit TTFT **5.73 s**,
> dual DSH agents **34.81 s**. See [Release notes](RELEASE-hy41.1.md),
> [deployment README](hy41/deploy/README.md) and [concurrency/L3 report](hy41/docs/CONCURRENCY2_1catrt.md).

## Highlights

| | Result |
|---|---|
| **Prefill** | **2,514–3,228 tok/s** across 2K–100K tokens on 4× V100-32GB (100K: **39.77 s / 2,514 tok/s**) |
| **Decode (MTP7)** | **88.9–120.7 tok/s** across 8K–100K context (100K: **11.25 ms/token / 88.9 tok/s**) |
| **Context** | **512K** production context; **532,608-token** Host-KV capacity with 24 GiB pinned RAM (FP16) |
| **Model footprint** | **160.1 GB** hybrid pack vs **440.5 GB** BF16 source (**63.7% smaller**) |
| **Quality** | MTP7 integrated acceptance **52/52**; L3 restart token signatures **16/16 exact**; p2/p3/pchat reference parity and 100K needle recall verified |
| **Serving** | OpenAI `/v1/chat/completions` (stream + non-stream), `reasoning_content` split, native Hy4.1 tool calls, image input, DSH provider overlay |

## Performance

<img src="hy41/docs/assets/performance.svg" alt="Hy4.1-flash performance on 4x Tesla V100: prefill and MTP7 decode throughput across 2K–100K context" width="100%">

Measured with `onecat bench` on **4× Tesla V100-SXM3-32GB (SM70)**, TP4, MTP7, FP16 KV, batch 1, cold prefix.
Baseline = 1CatRT v2.1.0 + initial Hy4.1 integration; final = this fork with tiled fused indexer,
incremental prefix snapshots, dynamic hot-KV pool, and tuned launch config. See
[Performance](hy41/docs/PERFORMANCE.md) and [Wiki › Performance](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Performance) for methodology and full tables.

| Context tokens | Prefill baseline → final | Decode baseline → final |
|---:|---:|---:|
| 2,048 | 3,046 → 3,013 tok/s | 113.0 → **117.2 tok/s** |
| 4,096 | 3,109 → 3,082 tok/s | 112.3 → **114.4 tok/s** |
| 8,192 | 3,137 → **3,228 tok/s** | 118.0 → **120.7 tok/s** |
| 16,384 | 2,992 → **3,130 tok/s** | 101.9 → **107.0 tok/s** |
| 32,768 | 2,602 → **2,766 tok/s** | 95.7 → **103.7 tok/s** |
| 100,000 | 2,252 → **2,514 tok/s** | 74.2 → **88.9 tok/s** |

Long-context highlights: 100K L3 restart cache hit with **9.04 s** cold-page-cache restore (warm page cache ≈4.3 s),
100K in-process prefix repeat **1.15 s** (99984 cached tokens), **512K** context service starts in **43.5 s**
with 532,608-token capacity. Full 512K prompt prefill latency was not benchmarked; capacity, startup, and short
smoke requests were verified.

## Quality

<img src="hy41/docs/assets/quality.svg" alt="Quality dashboard: acceptance checks, quantization error, perplexity probe and caveats" width="100%">

- **Reference parity**: p2/p3/pchat greedy tokens match reference, top-5 sets 5/5, repeats bit-exact;
  max reference logprob deltas −0.076 / −0.168 / +0.001 nats.
- **Long context & retrieval**: L2049/L4096/L8192 expected continuations exact; 100K needle probes at
  depth 10/50/90 recall `47-ALPHA-19`; repeats exact; no NaN or degenerate text.
- **Vision**: image224 → “Squares”, image96 → “Checkered”, image+long-text + needle → `47-ALPHA-19`;
  repeats exact.
- **L3 restart**: 52/52 checks pass, **16/16 token signatures exact**; three probes show small bounded
  logprob drift (≤0.065 nats) from prefix-cache replay geometry.
- **MTP7 vs MTP0**: **15/16** probes token-identical; the one difference is a near-tie continuation
  after both correctly recall the needle (margins ~0.1–0.2 nats). Details and all caveats are in
  [Quality](hy41/docs/QUALITY.md) and [Wiki › Quality](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quality).

## Dedicated quantized model & precision (highlight)

> **专用量化模型与专用精度 — how the 160 GB model and precision modes are made, and why they are faster.**

<img src="hy41/docs/assets/quantization.svg" alt="Hybrid pack size vs BF16 and Host-KV capacity by precision" width="100%">

### 1. Hybrid mixed-precision model pack (`160.1 GB`, −63.7% vs BF16)

| Component | Precision | Bits/weight | Notes |
|---|---|---:|---|
| Routed experts (41 layers × 512) | **NVFP4** (E2M1 + UE4M3 per-16 scale + fp32 matrix scale, 3 matrices gate/up/down) | 4.50 | GGML type-40-compatible blocks; weight NRMSE 8.12% on sampled experts |
| Dense projections (517 tensors) | **HQ8-32M** (`HQ8PACK1`: WHT-32 + int8 + fp16 per-32 scale, MSE scale search) | 8.50 | weight NRMSE 0.508%; native SM70 HQ8 kernels, no F16 materialization |
| Engram tables (4 layers) | **per-row int8** + fp32 scale | 8.33 | 100 B/row; row NRMSE 0.627% |
| Router / embedding / vision / DFly / norms | **BF16 / F32** | original | preserved byte-for-byte |

Quick sanity probe (4 teacher-forced short texts, BF16 vs hybrid): PPL 90.16 → 95.11 (+5.5%),
KL 0.102 nats, top-1 agreement 84.0%; a 12-row multiple-choice probe gives **12/12 identical selections**.
These are small probes, not a benchmark; full protocols and limitations are documented.

**How to build it** → [Quantization guide](hy41/docs/QUANTIZATION.md) ·
[Wiki › Quantized Model](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quantized-Model)

### 2. Hy4.1-specific precision modes

| Precision mode | Authoritative Host-KV / L3 format | 24 GiB capacity | Accuracy vs FP16 (clean fast path) | Performance advantage |
|---|---|---:|---|---|
| **FP16** (default) | 774,144 B/page | 33,288 blocks · **532,608 tokens** | reference | exact; production 512K |
| **FP8 E4M3** (`--kv-codec fp8`) | 387,072 B/page, static scale 1.0 | 66,576 blocks · **1,065,216 tokens** | 6/6 probes bit-identical; overflow L16384/L61439 tokens equal (max Δlp 1.3e-3 / 7.1e-5) | 2× Host-KV capacity; 100K L3 entry 4.91→**2.50 GB**; ~10% faster decode round from half host reads |
| **HQ8-like A** (`--kv-codec hq8`) | 389,760 B/page (int8 cmpr/kpe + 2× fp16 scale) | 66,117 blocks · **1,057,872 tokens** | 6/6 probes bit-identical; L16384 max Δlp 2.1e-4; fewer flips than FP8 (91 vs 168) | 2× capacity with better fidelity than FP8; 100K L3 entry **2.51 GB**; 512K/1M startup verified |

Key advantage: **the same model gains ~2× context and ~2× denser L3 cache** by switching the authoritative
Host-KV/L3 page format while GPU hot layers and attention math stay FP16. GPU hot cache is FP16; planners
auto-cap prefill chunks (100K→4096, 512K→2048, 1M→1024) to keep indexer/attention scratch bounded.
HQ8-like A trades a little speed for higher precision; FP8 maximizes speed/capacity; FP16 remains the
lossless default. See [Precision modes](hy41/docs/PRECISION.md) and
[Wiki › Precision Modes](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Precision-Modes).

## Features

- **Hy4.1-flash native model**: 42 layers (12 DSA + 30 SWA), MLA with gated attention, iHC 4-stream
  hyper-connections, 4-layer Engram, 27-layer ViT + 3D MRoPE, DFly 2.1 MTP drafter, 512K+ positions.
- **SM70 kernels (ABI 20400)**: tiled WMMA prefill attention, split-K decode attention, QPN2 NVFP4 MoE,
  HQ8-32M dense GEMM, IndexPool compressed score/selection, Engram gather, vision, Host-KV FP16/FP8/HQ8,
  iHC kernels.
- **Long context**: IndexPool sparse DSA (2048-token selected pools), segmented prefill past 65,536
  keys, prefix/IndexPool snapshots on host RAM, persistent SSD L3 prefix cache with TP4 dedup.
- **Serving**: OpenAI-compatible `/v1/chat/completions` (SSE streaming, `reasoning_content` split,
  native Hy4.1 tool-call parser, grammar/stop masks, image inputs), `/v1/models`, `/v1/1cat/status`,
  `/metrics`, plus DeepSeek Harness provider overlay.
- **This fork's performance work**: tiled all-head IndexPool GEMM + fused score epilogue + per-tile
  selection (~406 MB VRAM saved at chunk 4096); reusable incremental decode-frontier prefix snapshots;
  MTP0 long-context segmented-prefill fix; dynamic free-VRAM hot-KV pool; 512K production recipe.

## Quick start

```bash
# 1) Build 1CatRT + SM70 library from this fork (see hy41/docs/USAGE.md for prerequisites)
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 16
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

# 2) Create the Hy4.1 hybrid pack (quantization toolkit in hy41/quant)
#    Then convert hybrid pack -> .1cw for TP4 (HQ8 dense + QPN2 experts + DFly):
onecat pack --model models/hy41-flash/hybrid --out models/hy41-flash/pack-tp4-full \
  --tp 4 --qpn2 --dense hq8 --include-dfly

# 3) Serve with 512K context, Host-KV, SSD L3 cache and MTP7
bash hy41/deploy/run_hy41_service.sh

# 4) Verify
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hybrid","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'
```

The runtime needs about **24 GiB pinned host RAM** (Host-KV) + **64 GiB SSD** (L3) for the default 512K
recipe; VRAM remains around 30–31 GiB per V100 for weights + workspaces + FP16 hot KV. See
[Usage](hy41/docs/USAGE.md) and [Wiki › Usage](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Usage).

## Documentation & Wiki

| Resource | Contents |
|---|---|
| [Wiki Home](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki) | Navigation hub |
| [Wiki › Usage](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Usage) | Build, quantize, pack, serve, 512K recipe, APIs, DSH |
| [Wiki › Quantized Model](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quantized-Model) | Dedicated hybrid quantization recipe & reproduction |
| [Wiki › Precision Modes](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Precision-Modes) | FP16 / FP8 / HQ8 Host-KV & L3, capacity and trade-offs |
| [Wiki › Performance](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Performance) | Full benchmarks, methodology, optimizations |
| [Wiki › Quality](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quality) | Parity, acceptance, KV fidelity, MTP7 vs MTP0, caveats |
| [Wiki › Architecture](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Architecture) | Model mapping and SM70 runtime design |
| [hy41/docs/](hy41/docs/) | Same material in-repo for offline reading |

## Scope, limitations & honesty

- **512K context** capacity/startup/short smoke are verified; a full 512K-token prefill was **not**
  benchmarked. 100K prefill is 39.77 s in the packed benchmark (2,514 tok/s).
- **KV quantization is opt-in**: FP16 is default and lossless; FP8/HQ8 can flip near-ties on hard
  prompts (documented with margins). FP8 has larger drift than HQ8.
- **MTP7 vs MTP0** near-tie flips are expected at low margins; all 16 probe signatures match except one
  continuation token after a correct needle answer.
- **MTP0** mode passed 51/52 acceptance checks; one 100K prefix-extension logprob delta (0.096 nats)
  exceeds the strict 0.05 threshold while tokens are exact.
- **Precision/language caveats** for quantization probes: only a small sanity set was used; see
  [Quality](hy41/docs/QUALITY.md).
- **Model weights are not included** in this repository (160 GB pack); use the quantization pipeline or
  obtain the model from its publisher. The model and weights remain subject to their own license.

## Upstream & license

This repository is a **fork of [1CatAI/1CatRT](https://github.com/1CatAI/1CatRT) v2.1.0**.
The upstream engine and this fork are distributed under the **MIT + NO CLAUDE License (MITNC-1.0)** —
see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party notices (e.g. NumPy)
are documented in [hy41/THIRD_PARTY_NOTICES.md](hy41/THIRD_PARTY_NOTICES.md).
`Hy4.1-flash` is developed by Tencent-Hunyuan; this fork is an independent inference integration and
is not affiliated with or endorsed by Tencent.
