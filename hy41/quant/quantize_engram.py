#!/usr/bin/env python3
"""Quantize the four Hy4.1 Engram tables to row-wise int8.

Each row is 100 bytes: a little-endian f32 scale (amax/127) followed by 96
signed int8 codes.  Each table is concatenated in layer order 1, 11, 21, 31;

offsets are recorded in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LAYERS = [1, 11, 21, 31]
ROW_DIM = 96
ROW_BYTES = 100


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def header_and_base(path: Path, rev: str):
    if path.exists():
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            return h, 8 + n
    import urllib.request
    url = f"https://www.modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash/resolve/{rev}/{path.name}"
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "hy41-quant"})
            with urllib.request.urlopen(req, timeout=60) as r:
                n = struct.unpack("<Q", r.read(8))[0]
            req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8+n-1}", "User-Agent": "hy41-quant"})
            with urllib.request.urlopen(req, timeout=60) as r:
                h = json.loads(r.read(n))
            return h, 8 + n
        except Exception:
            time.sleep(3)
    raise RuntimeError("cannot fetch header")


def _worker(args):
    module_idx, layer, src_path, data_off, rows, dst_path, dst_off, chunk_rows = args
    t0 = time.time()
    fd = os.open(src_path, os.O_RDONLY)
    out_fd = os.open(dst_path, os.O_RDWR)
    done_rows = 0
    try:
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            n = r1 - r0
            raw = os.pread(fd, n * ROW_DIM * 2, data_off + r0 * ROW_DIM * 2)
            if len(raw) != n * ROW_DIM * 2:
                raise RuntimeError(f"short read module {layer} rows {r0}:{r1}")
            u = np.frombuffer(raw, dtype="<u2").reshape(n, ROW_DIM)
            x = (u.astype(np.uint32) << 16).view(np.float32)
            amax = np.abs(x).max(axis=1, keepdims=True)
            scale = np.maximum(amax / np.float32(127.0), np.float32(1e-12)).astype(np.float32)
            q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
            out = np.empty((n, ROW_BYTES), dtype=np.uint8)
            out[:, :4] = np.ascontiguousarray(scale).view(np.uint8).reshape(n, 4)
            out[:, 4:] = q.view(np.uint8)
            os.pwrite(out_fd, out.tobytes(), dst_off + r0 * ROW_BYTES)
            done_rows += n
    finally:
        os.close(fd)
        os.close(out_fd)
    return module_idx, layer, done_rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="models/hy41-flash/bf16")
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "tensor_manifest.json"))
    ap.add_argument("--listing", default=str(ROOT / "metadata" / "files_modelscope.json"))
    ap.add_argument("--out", default="models/hy41-flash/work/engram.int8.bin")
    ap.add_argument("--result", default=str(ROOT / "metadata" / "engram_quantized.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-rows", type=int, default=262144)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--skip-hash", action="store_true")
    args = ap.parse_args()

    tensors = json.loads(Path(args.manifest).read_text())
    listing = {f["Path"]: f["Size"] for f in json.loads(Path(args.listing).read_text())["Data"]["Files"]}
    revs = {f["Path"]: (f.get("Revision") or "master") for f in json.loads(Path(args.listing).read_text())["Data"]["Files"]}
    dst_path = Path(args.out)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    tables = []
    total_rows = 0
    for L in LAYERS:
        key = f"model.layers.{L}.engram_layer.multi_head_embedding.embedding.weight"
        t = tensors[key]
        rows = int(t["shape"][0])
        shard = t["shard"]
        src = Path(args.bf16_dir) / shard
        h, base = header_and_base(src, revs[shard])
        data_off = base + h[key]["data_offsets"][0]
        tables.append({
            "module": len(tables), "layer": L, "key": key, "rows": rows,
            "shard": shard, "source": str(src), "data_off": data_off,
            "dst_off": total_rows * ROW_BYTES, "done": False,
            "shard_size": listing[shard],
        })
        total_rows += rows
    total_bytes = total_rows * ROW_BYTES
    if dst_path.exists() and dst_path.stat().st_size != total_bytes:
        raise SystemExit(f"bad existing output size {dst_path.stat().st_size} != {total_bytes}")
    if not dst_path.exists():
        with dst_path.open("wb") as f:
            f.truncate(total_bytes)
    log(f"tables={len(tables)} rows={total_rows} bytes={total_bytes}")

    pending = [t for t in tables]
    while pending:
        ready = [t for t in pending if Path(t["source"]).is_file()
                 and Path(t["source"]).stat().st_size == t["shard_size"]]
        if not ready:
            if not args.wait:
                raise SystemExit("missing Engram shards")
            log("waiting for Engram source shards")
            time.sleep(60)
            continue
        tasks = [(t["module"], t["layer"], t["source"], t["data_off"], t["rows"],
                  str(dst_path), t["dst_off"], args.chunk_rows) for t in ready]
        log(f"ready modules={[t['layer'] for t in ready]}")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
            futs = [ex.submit(_worker, a) for a in tasks]
            for fut in as_completed(futs):
                mod, layer, n, dt = fut.result()
                log(f"module {mod} layer {layer}: {n} rows in {dt:.1f}s")
        for t in ready:
            pending.remove(t)

    # Sample validation: first, middle, last row of each table.
    validation = []
    for t in tables:
        with open(t["source"], "rb") as f:
            for rr in (0, t["rows"] // 2, t["rows"] - 1):
                f.seek(t["data_off"] + rr * ROW_DIM * 2)
                u = np.frombuffer(f.read(ROW_DIM * 2), dtype="<u2")
                ref = (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                with open(dst_path, "rb") as g:
                    g.seek(t["dst_off"] + rr * ROW_BYTES)
                    row = g.read(ROW_BYTES)
                scale = float(np.frombuffer(row[:4], "<f4")[0])
                rec = np.frombuffer(row[4:], dtype=np.int8).astype(np.float32) * scale
                err = float(np.sqrt(np.mean((ref - rec) ** 2) / np.mean(ref * ref)))
                validation.append({"layer": t["layer"], "row": rr, "nrmse": err})
        log(f"validated layer {t['layer']}: {[v['nrmse'] for v in validation if v['layer']==t['layer']]}")

    sha = None
    if not args.skip_hash:
        h = hashlib.sha256()
        with open(dst_path, "rb") as f:
            while True:
                b = f.read(16 << 20)
                if not b:
                    break
                h.update(b)
        sha = h.hexdigest()
        log(f"sha256 {sha}")
    for t in tables:
        t["done"] = True
    manifest = {
        "format": "hy41-engram-int8-row-v1",
        "row_bytes": ROW_BYTES, "row_dim": ROW_DIM,
        "row_layout": "f32 scale (amax/127), then 96 int8 codes",
        "rows": total_rows, "bytes": total_bytes,
        "module_order": LAYERS, "tables": tables,
        "sha256": sha, "validation": validation,
        "output": str(dst_path), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    Path(args.result).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    log(f"wrote {args.result}")


if __name__ == "__main__":
    main()
