#!/usr/bin/env python3
"""Quantize Hy4.1 dense BF16 projections to an HQ8PACK1 pack (HQ8-32M).

Selection (matches the confirmed recipe): lm_head.weight plus BF16 2-D
`.weight` tensors under model.layers.*.self_attn.* (incl. compressed_indexer),
mlp.shared_experts.*, mlp.routed_expert_{up,down}_proj, layer-0 dense MLP
{gate,up,down}_proj and engram_layer.{key_projs.N,value_proj}, with
cols % 32 == 0.  Everything else stays BF16/F32 in rest.safetensors.

The pack uses the exact HQ8PACK1 container + HQ8-32M codec of
the self-contained hq8_codec.py reference implementation in this directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from hq8_codec import (  # noqa: E402
    ALIGN, BLOCK_SIZE, CODEC_ID, DIR_ENTRY_BYTES, HEADER_BYTES, MAGIC,
    VERSION, WHT_GROUP, quantize_hq8_rows, dequant_hq8_rows,
)

SEL_RE = re.compile(
    r"^(lm_head\.weight"
    r"|model\.layers\.\d+\.self_attn\.[A-Za-z_.]+\.weight"
    r"|model\.layers\.\d+\.mlp\.shared_experts\.[a-z_]+\.weight"
    r"|model\.layers\.\d+\.mlp\.routed_expert_(up|down)_proj\.weight"
    r"|model\.layers\.0\.mlp\.(gate|up|down)_proj\.weight"
    r"|model\.layers\.\d+\.engram_layer\.(key_projs\.\d+|value_proj)\.weight)$")


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def select_tensors(manifest: dict):
    out = []
    for name, t in manifest.items():
        if t["dtype"] != "BF16" or len(t["shape"]) != 2:
            continue
        rows, cols = t["shape"]
        if cols % WHT_GROUP or not SEL_RE.match(name):
            continue
        out.append({"name": name, "rows": rows, "cols": cols,
                    "shard": t["shard"], "data_off": t["data_offsets"][0]})
    out.sort(key=lambda e: e["name"])
    return out


def align(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


def plan_layout(entries):
    names = bytearray()
    for e in entries:
        nb = e["name"].encode("utf-8")
        e["name_off"] = len(names)
        e["name_len"] = len(nb)
        names += nb
    header_bytes = align(HEADER_BYTES + len(entries) * DIR_ENTRY_BYTES + len(names))
    off = header_bytes
    for e in entries:
        e["codes_off"] = off
        e["codes_bytes"] = e["rows"] * e["cols"]
        off = align(off + e["codes_bytes"])
        e["scales_off"] = off
        e["scales_bytes"] = e["rows"] * (e["cols"] // WHT_GROUP) * 2
        off = align(off + e["scales_bytes"])
        e["end_off"] = off
    return header_bytes, bytes(names), off


def write_header(path: Path, entries, header_bytes: int, names: bytes, total: int):
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into("<8sIIIIQQQIIII", hdr, 0,
                     MAGIC, VERSION, header_bytes, len(entries), 0x1,
                     header_bytes, total - header_bytes, total,
                     WHT_GROUP, BLOCK_SIZE, CODEC_ID, 0)
    body = bytearray(hdr)
    for e in entries:
        body += struct.pack("<IHHIIQQQQQQ",
                            e["name_off"], e["name_len"], 0x1, e["rows"], e["cols"],
                            e["codes_off"], e["scales_off"],
                            e["codes_bytes"], e["scales_bytes"], e["end_off"], 0)
    body += names
    assert len(body) <= header_bytes, (len(body), header_bytes)
    body += b"\0" * (header_bytes - len(body))
    fd = os.open(str(path), os.O_WRONLY)
    try:
        os.pwrite(fd, bytes(body), 0)
        os.fsync(fd)
    finally:
        os.close(fd)


def shard_header(path: Path):
    """Return (json_header, data_base_offset) for a local safetensors shard."""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def worker_init(out_path):
    global OUT_FD
    OUT_FD = os.open(out_path, os.O_RDWR)


def _process(e):
    t0 = time.time()
    path = Path(e["abs_path"])
    hdr, base = shard_header(path)
    off = base + hdr[e["name"]]["data_offsets"][0]
    rows, cols = e["rows"], e["cols"]
    chunk = max(1, min(rows, (64 << 20) // (cols * 2)))
    err = energy = 0.0
    fd = os.open(str(path), os.O_RDONLY)
    try:
        for r0 in range(0, rows, chunk):
            nr = min(chunk, rows - r0)
            raw = os.pread(fd, nr * cols * 2, off + r0 * cols * 2)
            if len(raw) != nr * cols * 2:
                raise RuntimeError(f"short read {e['name']} r{r0}")
            w = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(nr, cols)
            q, d = quantize_hq8_rows(w)
            os.pwrite(OUT_FD, np.ascontiguousarray(q).tobytes(),
                      e["codes_off"] + r0 * cols)
            os.pwrite(OUT_FD, np.ascontiguousarray(d).tobytes(),
                      e["scales_off"] + r0 * (cols // WHT_GROUP) * 2)
            rec = dequant_hq8_rows(q, d)
            w64 = w.astype(np.float64)
            diff = w64 - rec.astype(np.float64)
            err += float(np.einsum("ij,ij->", diff, diff))
            energy += float(np.einsum("ij,ij->", w64, w64))
    finally:
        os.close(fd)
    return {"name": e["name"], "rows": rows, "cols": cols,
            "nrmse": (err / energy) ** 0.5 if energy else 0.0,
            "secs": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="models/hy41-flash/bf16")
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "tensor_manifest.json"))
    ap.add_argument("--listing", default=str(ROOT / "metadata" / "files_modelscope.json"))
    ap.add_argument("--out", default="models/hy41-flash/work/dense.hq8")
    ap.add_argument("--pack-manifest", default=str(ROOT / "metadata" / "dense_hq8_manifest.json"))
    ap.add_argument("--metrics", default=str(ROOT / "metadata" / "dense_hq8_metrics.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    tensors = json.loads(Path(args.manifest).read_text())
    listing = {f["Path"]: f["Size"] for f in
               json.loads(Path(args.listing).read_text())["Data"]["Files"]}
    entries = select_tensors(tensors)
    log(f"selected {len(entries)} dense tensors, "
        f"{sum(e['rows']*e['cols'] for e in entries)} params")

    out = Path(args.out)
    header_bytes, names, total = plan_layout(entries)
    if out.exists() and out.stat().st_size != total:
        raise SystemExit(f"{out} size {out.stat().st_size} != {total}")
    if not out.exists():
        with out.open("wb") as f:
            f.truncate(total)
    write_header(out, entries, header_bytes, names, total)

    for e in entries:
        e["abs_path"] = str(Path(args.bf16_dir) / e["shard"])

    pending = list(entries)
    done = []
    while pending:
        ready = [e for e in pending
                 if Path(e["abs_path"]).is_file()
                 and Path(e["abs_path"]).stat().st_size == listing[e["shard"]]]
        if ready:
            with mp.get_context("fork").Pool(args.workers, initializer=worker_init,
                                             initargs=(str(out),)) as pool:
                for res in pool.imap_unordered(_process, ready, chunksize=1):
                    done.append(res)
                    if len(done) % 25 == 0:
                        log(f"{len(done)}/{len(entries)} tensors done")
            pending = [e for e in pending if e not in ready]
        if pending and args.wait:
            log(f"waiting for shards; pending={len(pending)}")
            time.sleep(30)
        elif pending:
            raise SystemExit(f"missing shards for {len(pending)} tensors")

    done.sort(key=lambda r: r["name"])
    pm = {"magic": "HQ8PACK1", "codec": "HQ8-32M", "pack": str(out),
          "header_bytes": header_bytes, "bytes": total, "count": len(entries),
          "entries": [{k: e[k] for k in ("name", "rows", "cols", "codes_off",
                                         "scales_off", "codes_bytes",
                                         "scales_bytes")} for e in entries]}
    Path(args.pack_manifest).write_text(json.dumps(pm, ensure_ascii=False, indent=1))

    h = hashlib.sha256()
    with out.open("rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    sha = h.hexdigest()
    worst = sorted(done, key=lambda r: -r["nrmse"])[:10]
    mm = {"sha256": sha, "tensors": len(done),
          "params": sum(r["rows"] * r["cols"] for r in done),
          "mean_nrmse": sum(r["nrmse"] for r in done) / max(1, len(done)),
          "worst": worst,
          "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    Path(args.metrics).write_text(json.dumps(mm, ensure_ascii=False, indent=1))
    log(f"done: {len(done)} tensors, sha256 {sha}, mean_nrmse "
        f"{mm['mean_nrmse']*100:.3f}%")


if __name__ == "__main__":
    main()
