# Hy4.1-flash Dedicated Quantization Toolkit

Self-contained Python/NumPy reference toolkit that turns the BF16
`Tencent-Hunyuan/Hy4.1-flash` checkpoint into the custom mixed-precision hybrid pack
consumed by 1CatRT's Hy4.1 loader. Full method, formats, quality data, and caveats are in
[`../docs/QUANTIZATION.md`](../docs/QUANTIZATION.md).

## Output recipe (≈160.1 GB, −63.66% vs 440.5 GB BF16)

| File | Format | Size |
|---|---|---:|
| `experts.nvfp4.bin` | 20,992 slots × gate/up/down NVFP4 + fp32 scales | 83,576,037,376 B |
| `engram.int8.bin` | 660,006,416 rows: f32 scale + 96 int8 | 66,000,641,600 B |
| `dense.hq8` | 517 tensors, HQ8-32M (`HQ8PACK1`) | 6,963,188,224 B |
| `rest.safetensors` | 1,365 remaining tensors (BF16/F32) | 3,547,501,188 B |

## Files

| Script | Role |
|---|---|
| `download_hy41.py` | resumable ModelScope download + SHA-256 verification |
| `quantize_experts.py` + `codec_nvfp4.py` | NVFP4 expert slots (GGML type-40 block layout) |
| `quantize_dense.py` + `hq8_codec.py` | HQ8-32M dense projections (`HQ8PACK1`) |
| `quantize_engram.py` | per-row int8 Engram tables |
| `build_rest.py` | copy remaining tensors to `rest.safetensors` |
| `build_hybrid_dir.py` | assemble the final hybrid pack directory + manifests |
| `build_manifest.py` | rebuild tensor manifest from remote safetensors headers |
| `metadata/` | ModelScope listing, tensor manifest, reference pack metrics |
| `model_meta/` | sanitized `config.json`, `quantization_manifest.json`, model license |

## Quick run (from repository root)

```bash
# 1) Download BF16 source (~440 GB)
python3 hy41/quant/download_hy41.py --dest models/hy41-flash/bf16 --jobs 4

# 2) Make work dirs and quantize (run from hy41/quant for default manifest paths)
mkdir -p models/hy41-flash/work
cd hy41/quant
python3 quantize_experts.py --bf16-dir ../../models/hy41-flash/bf16 \
  --out ../../models/hy41-flash/work/experts.nvfp4.bin
python3 quantize_dense.py --bf16-dir ../../models/hy41-flash/bf16 \
  --out ../../models/hy41-flash/work/dense.hq8
python3 quantize_engram.py --bf16-dir ../../models/hy41-flash/bf16 \
  --out ../../models/hy41-flash/work/engram.int8.bin
python3 build_rest.py --bf16-dir ../../models/hy41-flash/bf16 \
  --out ../../models/hy41-flash/work/rest.safetensors
HY41_MODEL_ROOT=../../models/hy41-flash python3 build_hybrid_dir.py
cd ../..

# 3) Convert hybrid pack to TP4 .1cw (after building onecat)
onecat pack --model models/hy41-flash/hybrid --out models/hy41-flash/pack-tp4-full \
  --tp 4 --qpn2 --dense hq8 --include-dfly
```

Notes:
- The reference codecs are self-contained (`codec_nvfp4.py`, `hq8_codec.py`) and were
  cross-checked against the reference implementations during development.
- `metadata/tensor_manifest.json` and `metadata/files_modelscope.json` are included so the
  scripts can run without re-fetching headers; `model_meta/config.json` includes the
  `hy41_quant` description.
- The quantized pack is a custom format; it is consumed by this fork's 1CatRT Hy4.1 loader,
  not by stock transformers/vLLM.
- The reference pack's BF16 source was deleted after building; the downloader and manifests
  allow a full rebuild from the public checkpoint.
- Small accuracy probes (see docs): mean top-1 agreement 84.0%, KL 0.102 nats, PPL
  90.16 → 95.11 on 4 short texts; 12-row multiple-choice selection 12/12 identical.
  These are sanity probes, not benchmarks.
