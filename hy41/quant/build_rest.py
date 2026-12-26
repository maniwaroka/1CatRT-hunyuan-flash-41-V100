#!/usr/bin/env python3
"""Write rest.safetensors: every Hy4.1 tensor not covered by the HQ8 pack,
the NVFP4 expert slots or the Engram int8 tables, copied byte-for-byte from
the BF16 source shards into one standard safetensors file.

Coverage rules must match quantize_dense.py (HQ8 selection), codec_nvfp4.py
(experts gate_up_proj/down_proj) and quantize_engram.py (the four
multi_head_embedding tables).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from quantize_dense import select_tensors  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def covered(name: str) -> bool:
    if name.endswith("mlp.experts.gate_up_proj") or name.endswith("mlp.experts.down_proj"):
        return True
    if name.endswith("engram_layer.multi_head_embedding.embedding.weight"):
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="models/hy41-flash/bf16")
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "tensor_manifest.json"))
    ap.add_argument("--listing", default=str(ROOT / "metadata" / "files_modelscope.json"))
    ap.add_argument("--out", default="models/hy41-flash/work/rest.safetensors")
    ap.add_argument("--result", default=str(ROOT / "metadata" / "rest_manifest.json"))
    args = ap.parse_args()

    tensors = json.loads(Path(args.manifest).read_text())
    listing = {f["Path"]: f["Size"] for f in
               json.loads(Path(args.listing).read_text())["Data"]["Files"]}

    dense_names = {e["name"] for e in select_tensors(tensors)}
    items = []
    for name, t in sorted(tensors.items()):
        if name in dense_names or covered(name):
            continue
        items.append((name, t))
    log(f"rest tensors={len(items)} bytes={sum(t['bytes'] for _, t in items)}")

    # Layout: header JSON + concatenated raw tensor bytes (safetensors rules).
    header = {}
    off = 0
    for name, t in items:
        header[name] = {"dtype": t["dtype"], "shape": t["shape"],
                        "data_offsets": [off, off + t["bytes"]]}
        off += t["bytes"]
    hj = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(hj)) % 8
    hj += b" " * pad
    hdr_bytes = struct.pack("<Q", len(hj)) + hj
    total = len(hdr_bytes) + off

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    h.update(hdr_bytes)
    hdr_cache = {}
    with out.open("wb") as f:
        f.write(hdr_bytes)
        for name, t in items:
            shard = Path(args.bf16_dir) / t["shard"]
            if not shard.is_file() or shard.stat().st_size != listing[t["shard"]]:
                raise SystemExit(f"source shard missing/incomplete: {shard}")
            if t["shard"] not in hdr_cache:
                with shard.open("rb") as g:
                    n = struct.unpack("<Q", g.read(8))[0]
                    g.read(n)
                hdr_cache[t["shard"]] = 8 + n
            base = hdr_cache[t["shard"]]
            with shard.open("rb") as g:
                g.seek(base + t["data_offsets"][0])
                remaining = t["bytes"]
                while remaining:
                    b = g.read(min(remaining, 16 << 20))
                    if not b:
                        raise SystemExit(f"short source {shard}:{name}")
                    f.write(b)
                    h.update(b)
                    remaining -= len(b)
    sha = h.hexdigest()
    log(f"wrote {out} ({total} bytes) sha256 {sha}")

    # Verify with the safetensors reader if available, else structural check.
    try:
        from safetensors import safe_open
        with safe_open(str(out), framework="np") as so:
            keys = set(so.keys())
        assert keys == set(header), (len(keys), len(header))
        log("safetensors reader verified all keys")
    except ImportError:
        log("safetensors module unavailable; structural check only")

    Path(args.result).write_text(json.dumps({
        "format": "safetensors", "file": str(out), "bytes": total,
        "header_bytes": len(hdr_bytes), "tensors": len(items),
        "sha256": sha,
        "note": "BF16/F32/I32 tensors kept at original precision; byte-identical payloads vs BF16 source",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
