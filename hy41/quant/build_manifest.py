#!/usr/bin/env python3
"""Fetch all Hy4.1 safetensors headers and build a source tensor manifest.

Only header metadata is read (HTTP Range), so this can run while the full
download is in progress.  It also reports parameter counts and size estimates
for the intended mixed-precision recipe.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "https://www.modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash/resolve"


def fetch(url, start, end, tries=5):
    import time
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}", "User-Agent": "hy41-manifest"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError("short range")
            return data
        except Exception:
            if t + 1 == tries:
                raise
            time.sleep(2 * (t + 1))


def get_header(item):
    path = item["Path"]
    rev = item.get("Revision") or "master"
    url = f"{BASE}/{rev}/{path}"
    n = struct.unpack("<Q", fetch(url, 0, 7))[0]
    h = json.loads(fetch(url, 8, 8 + n - 1))
    return path, rev, h


def main():
    items = json.loads((ROOT / "metadata" / "files_modelscope.json").read_text())["Data"]["Files"]
    shards = sorted([x for x in items if x["Type"] == "blob" and x["Path"].endswith(".safetensors")],
                    key=lambda x: x["Path"])
    headers = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(get_header, s): s["Path"] for s in shards}
        for i, f in enumerate(as_completed(futs), 1):
            p, rev, h = f.result()
            headers[p] = {"revision": rev, "header": h}
            print(f"[{i}/{len(shards)}] {p} {len(h)} tensors", flush=True)
    manifest = {"files": headers}
    (ROOT / "metadata" / "source_headers.json").write_text(json.dumps(manifest, ensure_ascii=False))
    # Tensor manifest
    tensors = {}
    for shard, rec in headers.items():
        for name, meta in rec["header"].items():
            if name == "__metadata__":
                continue
            tensors[name] = {
                "shard": shard,
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "data_offsets": meta["data_offsets"],
                "n": math.prod(meta["shape"]),
                "bytes": meta["data_offsets"][1] - meta["data_offsets"][0],
            }
    (ROOT / "metadata" / "tensor_manifest.json").write_text(json.dumps(tensors, ensure_ascii=False))
    total = sum(t["bytes"] for t in tensors.values())
    print("tensors", len(tensors), "bytes", total)
    # Group counts
    import re
    groups = {}
    for name, t in tensors.items():
        if ".experts.gate_up_proj" in name or ".experts.down_proj" in name:
            g = "experts"
        elif ".engram_layer.multi_head_embedding.embedding.weight" in name:
            g = "engram_table"
        elif name.startswith("vit."):
            g = "vision"
        elif name.startswith("model.dfly_layers."):
            g = "dfly"
        elif ".mlp.gate.weight" in name:
            g = "router"
        elif ".self_attn." in name or ".linear_attn." in name or ".compressed_indexer." in name:
            g = "attention"
        elif ".shared_experts." in name:
            g = "shared_expert"
        elif ".mlp." in name:
            g = "dense_or_latent"
        elif "embed_tokens" in name or "lm_head" in name:
            g = "embed_head"
        elif "engram_layer" in name:
            g = "engram_proj"
        else:
            g = "other"
        groups.setdefault(g, {"tensors": 0, "params": 0, "bytes": 0, "dtypes": {}})
        groups[g]["tensors"] += 1
        groups[g]["params"] += t["n"]
        groups[g]["bytes"] += t["bytes"]
        groups[g]["dtypes"][t["dtype"]] = groups[g]["dtypes"].get(t["dtype"], 0) + t["n"]
    print(json.dumps(groups, ensure_ascii=False, indent=2))
    (ROOT / "metadata" / "group_summary.json").write_text(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
