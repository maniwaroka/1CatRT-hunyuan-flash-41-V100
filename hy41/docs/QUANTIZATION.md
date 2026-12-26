# Dedicated Quantized Model — Hy4.1 Hybrid Mixed-Precision Pack

This fork uses a **custom mixed-precision checkpoint** for Tencent-Hunyuan/Hy4.1-flash,
built from the original BF16 weights. It is not a drop-in Hugging Face/vLLM checkpoint;
the `hy41_quant` section of `config.json` describes the custom files, and 1CatRT's Hy4.1
packer/loader reads them natively.

## 1. Recipe at a glance

| Component | Format | Bits/weight | File |
|---|---|---:|---|
| Routed experts (layers 1–41, 512/layer) | **NVFP4**, three matrices gate/up/down per expert slot | ~4.50 | `experts.nvfp4.bin` |
| Dense projections (attention, shared/routed-expert projections, Engram key/value, lm_head; 517 tensors) | **HQ8-32M** (`HQ8PACK1`: WHT-32 + int8 + fp16 per-32 scale + MSE scale search) | 8.50 | `dense.hq8` |
| Engram tables (layers 1/11/21/31) | **per-row int8 + fp32 scale** | ~8.33 | `engram.int8.bin` |
| Router | BF16 | 16 | `rest.safetensors` |
| Token embedding, vision tower, DFly drafter, norms, HC, biases, small tensors | original BF16/F32 | original | `rest.safetensors` |

**Result:** 160,087,368,388 B (≈160.1 GB) vs 440,533,691,524 B (≈440.5 GB) BF16 source
(**63.66% smaller**, 36.34% of source size). 1,968 source tensors are covered exactly once:
517 dense + 82 expert tensors + 4 Engram tables + 1,365 rest tensors.

## 2. Why this recipe

- **Routed experts → NVFP4 (4.5 bpw)** is the best available fixed-rate format for Hy4.1
  on this GPU: weight NRMSE 8.12% on sampled experts, using the standard GGML type-40
  64-value block layout (4 UE4M3 scale bytes + 32 E2M1 code bytes) so existing NVFP4 readers
  and SM70 kernels can consume it. V100 has no FP4/FP8 tensor cores, so decode/prefill
  dequantizes to FP16 in registers/shared memory (W4A16-style compute).
- **Dense projections → HQ8-32M (8.5 bpw)** keeps 517 dense matrices (6.55B parameters)
  compact and accurate (0.508% mean weight NRMSE) with native SM70 kernels — no FP16 dense
  materialization. Compared to storing dense weights as FP16, this saves ~6 GB on disk and
  ~2.3 GB VRAM per rank in the pack (see `dense_hq8_metrics.json`).
- **Engram → per-row int8 (8.33 bpw)** keeps the 66 GB table small; measured row NRMSE
  0.627% on sampled layers. Per-row decoding matches the hot-path gather without group
  overhead. A group-16 variant was studied (+8% size, ~25% lower error) but not adopted.
- **Router / embedding / vision / DFly / norms stay BF16/F32** because they are small,
  sensitive, or outside the dense/expert compute paths.

### Candidate comparison (Hy4.1 expert samples, weight NRMSE — lower is better)

| Method | bpw | NRMSE | Note |
|---|---:|---:|---|
| **NVFP4 3-matrix (selected)** | 4.500 | **8.12%** | standard layout, existing readers/kernels |
| HQ4X B32 | 4.250 | 7.65% | better NRMSE but requires new GPU kernel |
| HQ4X B64 / B128 | 4.125 / 4.063 | 8.32% / 8.83% | worse than NVFP4 on Hy4.1 |
| MXFP4 RTN / MSE / +H32 | 4.250 | 11.80 / 11.21 / 11.20% | weight-domain Hadamard gives no gain for W4A16 |
| ECSQ entropy-coded estimate | 3.50–4.50 | 10.04→5.21% | rate-distortion estimate only; no bitstream/kernel |

## 3. File/format specification

### 3.1 `experts.nvfp4.bin`

- 20,992 slots, indexed `slot = (layer - 1) * 512 + expert` for layers 1..41.
- Each slot is **3,981,328 B**:
  `[gate NVFP4][up NVFP4][down NVFP4][f32 gate_scale][f32 up_scale][f32 down_scale][f32 0]`.
- Each of gate/up/down is a `1536×1536` matrix quantized to NVFP4:
  - per-matrix global fp32 scale `gs = amax / (6 * 448)`;
  - per-16-value group: one **UE4M3** scale chosen from 25 candidates around
    `amax_group / (6 * gs)` by minimum squared error;
  - values: **E2M1** round-to-nearest-even.
  - on-disk blocks: 64 values → 4 UE4M3 scale bytes + 32 packed E2M1 code bytes (36 B).
- The original HF fused `gate_up_proj` is split by rows: `gate = gate_up[:1536]`,
  `up = gate_up[1536:]`.

### 3.2 `dense.hq8` (`HQ8PACK1` container)

- 517 tensors / 6,553,534,464 parameters, 8.5 bpw.
- Per 32-value group along the row: WHT-32 rotation (float32, five butterfly stages,
  multiply by `1/√32`), int8 codes in `[-127, 127]` (RNE), one fp16 scale selected from
  15 candidates `0.70 + 0.025k` (`k=0..14`) minimizing block MSE.
- Container: `HQ8PACK1`, version 1, codec id 1, header 64 B, directory entry 64 B, 256-B
  alignment; per entry planar `codes[rows, cols]` int8 then `scales[rows, cols/32]` fp16.
- Reference implementation: [`hy41/quant/hq8_codec.py`](../quant/hq8_codec.py). The 1CatRT
  packer emits the same layout natively when `--dense hq8` is used.

### 3.3 `engram.int8.bin`

- Four tables in layer order `[1, 11, 21, 31]`.
- Row width 96 values; each row is 100 bytes: little-endian f32 scale (`amax / 127`) + 96
  signed int8 codes. 660,006,416 rows total → 66,000,641,600 B.

### 3.4 `rest.safetensors`

- 1,365 tensors not covered above, copied byte-for-byte from the BF16 source into one
  standard safetensors file (router, token embedding, vision, DFly, norms, HC, biases,
  lookup tables, etc.).

### 3.5 Manifest and config

- `config.json` includes the `hy41_quant` object with the recipe and output file names.
- `quantization_manifest.json` records per-file sizes and SHA-256 hashes, tensor counts,
  compression ratio, and quality probe summaries. Copies of key metadata are in
  [`hy41/quant/model_meta/`](../quant/model_meta/).

## 4. Building it yourself

The full toolkit is in [`hy41/quant/`](../quant/):

| Script | Role |
|---|---|
| `download_hy41.py` | resumable ModelScope download with SHA-256 verification |
| `quantize_experts.py` + `codec_nvfp4.py` | NVFP4 experts pipeline + self-contained codec |
| `quantize_dense.py` + `hq8_codec.py` | HQ8-32M dense pipeline + self-contained codec |
| `quantize_engram.py` | per-row int8 Engram tables |
| `build_rest.py` | copy remaining tensors to `rest.safetensors` |
| `build_hybrid_dir.py` | assemble final pack directory + manifests |
| `build_manifest.py` | rebuild tensor manifest from remote safetensors headers |
| `metadata/` | ModelScope file listing, tensor manifest, and recorded pack metrics |

Steps (see [Usage](USAGE.md#3-quantize-hy41-flash-dedicated-mixed-precision-pack) for exact
commands):

1. Download BF16 source to `models/hy41-flash/bf16/` (verify hashes).
2. Run `quantize_experts.py`, `quantize_dense.py`, `quantize_engram.py`, `build_rest.py`
   into `models/hy41-flash/work/`.
3. Run `build_hybrid_dir.py` to assemble `models/hy41-flash/hybrid/`.
4. Convert to `.1cw` with `onecat pack --model models/hy41-flash/hybrid --out
   models/hy41-flash/pack-tp4-full --tp 4 --qpn2 --dense hq8 --include-dfly`.

The original BF16 source was deleted after verification in the reference build; the included
downloader + manifests allow a full rebuild from the public ModelScope checkpoint. The
reference codecs in `hy41/quant/` are self-contained NumPy implementations (no dependency
on other local projects) and match the recorded pack arithmetic.

## 5. Measured quality

### 5.1 Weight-level checks

| Component | Metric | Result |
|---|---|---|
| Dense HQ8-32M | mean NRMSE over 517 tensors | **0.508%** (range 0.504–0.509% on samples) |
| Routed experts NVFP4 | NRMSE on sampled gate/up/down matrices | **8.12%** |
| Engram per-row int8 | row NRMSE on sampled layers | **0.627%** |
| Rest | byte-identical copy | 1,365 keys verified |

### 5.2 Small end-to-end sanity probe

Teacher-forced reference vs hybrid pack on four short texts (26–50 tokens, including Chinese;
GPU layer-streamed PyTorch reference, V100):

| Text | Tokens | PPL BF16 | PPL hybrid | KL (BF16‖hybrid) | top-1 agreement |
|---|---:|---:|---:|---:|---:|
| 0 | 49 | 12.066 | 13.070 | 0.0541 | 93.9% |
| 1 | 26 | 17.351 | 17.998 | 0.0264 | 88.5% |
| 2 | 44 | 104.528 | 110.073 | 0.1433 | 79.5% |
| 3 | 50 | 226.696 | 239.306 | 0.1847 | 74.0% |
| **mean** | | **90.160** | **95.112** | **0.1021 nats** | **84.0%** |

A 12-row multiple-choice probe gave BF16 5/12, hybrid 5/12, with **12/12 identical choices**.
These tiny probes verify that quantization preserves behavior; they are **not** a benchmark
and should not be compared to official leaderboard numbers. See [Quality](QUALITY.md) for
end-to-end inference checks on real chat/tool/vision/long-context prompts.

## 6. Notes and limitations

- Custom pack format: 1CatRT's Hy4.1 loader is required. It is not loadable by stock
  transformers/vLLM.
- Quantization error is larger on harder/longer texts (top-1 agreement 74% on the shortest
  probe's hardest text); the pack is a pragmatic 4.5-bit expert / 8.5-bit dense recipe, not a
  lossless compression.
- Full 440.5 GB BF16 source is required to rebuild; only the quantized 160 GB pack and small
  metadata are needed to run inference.
- Candidate formats (HQ4X B32, ECSQ, learned codecs) are documented for future work; they
  require new kernels and were not integrated.
