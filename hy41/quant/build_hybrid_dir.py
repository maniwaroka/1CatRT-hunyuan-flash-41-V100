#!/usr/bin/env python3
"""Assemble the final self-contained Hy4.1 hybrid pack directory.

Layout under models/hy41-flash/hybrid:
  config.json (+ hy41_quant field), generation_config.json, tokenizer.json,
  tokenizer_config.json, chat_template.jinja, processor_config.json, LICENSE
  packs:   experts.nvfp4.bin, dense.hq8, engram.int8.bin, rest.safetensors
  manifests: quantization_manifest.json + per-pack manifests
  README.md

Packs are hardlinked from work/ (same filesystem); small files are copied
from the BF16 source directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = Path(os.environ.get("HY41_MODEL_ROOT", "models/hy41-flash"))
BF16 = MODEL_ROOT / "bf16"
WORK = MODEL_ROOT / "work"
OUT = MODEL_ROOT / "hybrid"

SMALL = ["config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja",
         "processor_config.json", "preprocessor_config.json",
         "video_preprocessor_config.json", "configuration.json", "LICENSE"]

PACKS = ["experts.nvfp4.bin", "dense.hq8", "engram.int8.bin", "rest.safetensors"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SMALL:
        src = BF16 / name
        if src.is_file():
            shutil.copy2(src, OUT / name)

    cfg = json.loads((BF16 / "config.json").read_text(encoding="utf-8"))
    cfg["hy41_quant"] = {
        "recipe": {
            "routed_experts": "NVFP4 (E2M1 codes, UE4M3 per-16 scales, f32 matrix scale), three matrices gate/up/down per expert slot",
            "dense_projections": "HQ8-32M (WHT-32 rotated int8 + fp16 per-32 scale, HQ8PACK1 container)",
            "engram_tables": "per-row int8 (f32 scale = amax/127, 96 int8 codes per row)",
            "router": "BF16", "token_embedding": "BF16",
            "vision": "BF16", "dfly_drafter": "BF16",
            "norms_hc_small": "original precision",
        },
        "packs": {
            "experts": {"file": "experts.nvfp4.bin", "slot_bytes": 3981328,
                        "slots": 20992,
                        "slot_layout": "gate|up|down NVFP4 blocks + f32 gate/up/down scales + reserved zero",
                        "slot_index": "(layer-1)*512 + expert, layers 1..41"},
            "dense": {"file": "dense.hq8", "format": "HQ8PACK1 codec 1 (HQ8-32M)"},
            "engram": {"file": "engram.int8.bin", "row_bytes": 100,
                       "tables": [1, 11, 21, 31]},
            "rest": {"file": "rest.safetensors", "format": "safetensors"},
        },
    }
    (OUT / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    packs_info = {}
    for name in PACKS:
        src = WORK / name
        dst = OUT / name
        if not src.is_file():
            raise SystemExit(f"missing pack {src}")
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
        packs_info[name] = {"bytes": src.stat().st_size, "sha256": sha256(src)}
        print(f"{name}: {packs_info[name]['bytes']} bytes", flush=True)

    for mf in ["dense_hq8_manifest.json", "dense_hq8_metrics.json",
               "engram_quantized.json", "experts_quantized.json",
               "rest_manifest.json", "accuracy_results.json",
               "gpqa_results.json"]:
        src = ROOT / "metadata" / mf
        if src.is_file():
            shutil.copy2(src, OUT / mf)

    experts_mf = json.loads((ROOT / "metadata" / "experts_quantized.json").read_text())
    engram_mf = json.loads((ROOT / "metadata" / "engram_quantized.json").read_text())
    dense_mf = json.loads((ROOT / "metadata" / "dense_hq8_metrics.json").read_text())
    qm = {
        "model": "Tencent-Hunyuan/Hy4.1-flash hybrid mixed-precision pack",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "packs": packs_info,
        "source": {
            "repo": "Tencent-Hunyuan/Hy4.1-flash",
            "files_verified": 152,
            "safetensors_shards": 132,
            "bf16_bytes": 440533691524,
        },
        "output_bytes": sum(x["bytes"] for x in packs_info.values()),
        "compression_ratio_vs_bf16": round(
            sum(x["bytes"] for x in packs_info.values()) / 440533691524, 6),
        "reduction_vs_bf16": round(
            1 - sum(x["bytes"] for x in packs_info.values()) / 440533691524, 6),
        "accuracy_protocol": "4 short teacher-forced texts; GPQA 12-row raw-completion sanity probe (not official benchmark).",
        "counts": {
            "expert_slots": experts_mf.get("total_experts"),
            "dense_tensors": dense_mf.get("tensors"),
            "dense_params": dense_mf.get("params"),
            "engram_rows": engram_mf.get("rows"),
        },
        "quality": {
            "experts_nrmse_pct": round(
                max(v["nrmse"] for v in experts_mf["validation"]) * 100, 3),
            "dense_mean_nrmse_pct": round(dense_mf.get("mean_nrmse", 0) * 100, 3),
            "engram_row_nrmse_pct": round(max(
                v["nrmse"] for v in engram_mf["validation"]) * 100, 3),
        },
    }
    if (ROOT / "metadata" / "accuracy_results.json").is_file():
        qm["accuracy"] = json.loads(
            (ROOT / "metadata" / "accuracy_results.json").read_text())["aggregate"]
    (OUT / "quantization_manifest.json").write_text(
        json.dumps(qm, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'quantization_manifest.json'}", flush=True)

    acc = qm.get("accuracy", {})
    readme = f"""# Hy4.1-flash hybrid mixed-precision pack

Self-contained custom mixed-precision checkpoint for `Tencent-Hunyuan/Hy4.1-flash`,
built from the original BF16 checkpoint. Required files:

- `experts.nvfp4.bin`: routed experts (41 layers x 512 experts; gate/up/down NVFP4)
- `dense.hq8`: 517 dense projections in HQ8-32M (`HQ8PACK1`, 8.5 bpw)
- `engram.int8.bin`: four Engram tables, per-row int8 + f32 scale
- `rest.safetensors`: router, embeddings, vision, DFly drafter, norms, biases, etc.
- `config.json`, tokenizer/template files, and pack manifests

Total size is about 160.1 GB (63.7% smaller than the 440.5 GB BF16 checkpoint).

## Format summary

| Component | Format | Bits/weight |
|---|---|---:|
| Routed experts (layers 1..41, 512/layer) | NVFP4 (E2M1 + UE4M3 per-16 scale + fp32 matrix scale) | ~4.50 |
| Dense projections | HQ8-32M (WHT-32 + int8 + fp16 per-32 scale, `HQ8PACK1`) | 8.50 |
| Engram tables | per-row int8 + f32 scale (100 B/row) | ~8.33 |
| Router, embedding, vision, DFly, norms | original BF16/F32 | original |

## Usage

The packed model is consumed by the Hy4.1 support in 1CatRT: convert this
directory to a `.1cw` pack with `onecat pack --model <this dir> --out <pack dir>
--tp 4 --qpn2 --dense hq8 --include-dfly`. See the repository documentation and
wiki for the full build, quantization, precision and benchmark guides.

## Accuracy note

The reference accuracy probe is a small teacher-forced check (4 short texts)
plus a 12-row multiple-choice sanity probe; it is not a substitute for a full
benchmark suite. See `quantization_manifest.json` and `accuracy_results.json`.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {OUT / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
