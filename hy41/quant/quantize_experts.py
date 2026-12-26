#!/usr/bin/env python3
"""Quantize Hy4.1 routed experts from BF16 to NVFP4 expert slots.

Output is a flat, raw slot file.  Slot index is (layer-1)*512 + expert for
layers 1..41.  A slot is

    [gate NVFP4 blocks][up NVFP4 blocks][down NVFP4 blocks]
    [f32 gate_scale][f32 up_scale][f32 down_scale][f32 reserved=0]

with gate/up/down each one NVFP4 matrix (three-matrix layout aligned with
the three-matrix split layout).  The HF fused
gate_up_proj [3072,1536] is split by rows: gate=[:1536], up=[1536:].
Blocks use the exact GGML type-40 NVFP4 64-value block layout (4 UE4M3
scale bytes + 32 packed E2M1 code bytes per 64 values.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from codec_nvfp4 import (  # noqa: E402
    DN_BYTES, DN_SHAPE, EXPERTS_PER_LAYER, GU_BYTES, GU_SHAPE,
    SLOT_BYTES, TOTAL_EXPERTS, UP_BYTES, UP_SHAPE,
    decode_expert_slot, nvfp4_decode,
    nvfp4_quantize_matrix,
)
from codec_nvfp4 import make_expert_slot  # noqa: E402

LAYERS = 41
GU_FUSED = (3072, 1536)


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def header_and_base(path: Path, rev: str | None = None):
    if path.exists():
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            return h, 8 + n
    if not rev:
        return None, None
    url = f"https://www.modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash/resolve/{rev}/{path.name}"
    import time as _t
    last = None
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "hy41-quant"})
            with urllib.request.urlopen(req, timeout=60) as r:
                n = struct.unpack("<Q", r.read(8))[0]
            req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8+n-1}", "User-Agent": "hy41-quant"})
            with urllib.request.urlopen(req, timeout=60) as r:
                h = json.loads(r.read(n))
            return h, 8 + n
        except Exception as e:
            last = e
            _t.sleep(3)
    raise last


def build_layer_map(bf16_dir: Path, manifest_path: Path):
    tensors = json.loads(manifest_path.read_text())
    listing = {f["Path"]: (f.get("Revision") or "master")
               for f in json.loads((ROOT / "metadata" / "files_modelscope.json").read_text())["Data"]["Files"]}
    out = {}
    expected = {}
    for L in range(1, LAYERS + 1):
        rec = {}
        for name, key in (("gu", f"model.layers.{L}.mlp.experts.gate_up_proj"),
                          ("dn", f"model.layers.{L}.mlp.experts.down_proj")):
            t = tensors[key]
            path = bf16_dir / t["shard"]
            expected.setdefault(t["shard"], t["bytes"] + 8 + len(json.dumps({})))  # size checked separately
            h, base = header_and_base(path, listing.get(t["shard"]))
            if h is None:
                off = None
            else:
                assert h[key]["shape"] == ([512, 3072, 1536] if name == "gu" else [512, 1536, 1536])
                off = base + h[key]["data_offsets"][0]
            rec[name] = {
                "path": str(path), "key": key,
                "offset": off,
                "per": int(np.prod(h[key]["shape"][1:]) * 2) if h else None,
            }
        out[L] = rec
    return out


def layer_ready(info, listing_sizes):
    for rec in info.values():
        p = Path(rec["path"])
        if not p.is_file():
            return False
        if p.stat().st_size != listing_sizes[p.name]:
            return False
        if rec["offset"] is None:
            return False
    return True


def worker_init(out_path, done_path):
    global OUT_FD, DONE_FD
    OUT_FD = os.open(out_path, os.O_RDWR)
    DONE_FD = os.open(done_path, os.O_RDWR)


def _process(args):
    L, s, e, info = args
    gu_fd = os.open(info["gu"]["path"], os.O_RDONLY)
    dn_fd = os.open(info["dn"]["path"], os.O_RDONLY)
    n = 0
    t0 = time.time()
    try:
        for expert in range(s, e):
            slot = (L - 1) * EXPERTS_PER_LAYER + expert
            if os.pread(DONE_FD, 1, slot)[0] != 0:
                continue
            raw = os.pread(gu_fd, info["gu"]["per"], info["gu"]["offset"] + expert * info["gu"]["per"])
            if len(raw) != info["gu"]["per"]:
                raise RuntimeError(f"short gate_up read L{L} e{expert}")
            gu = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(GU_FUSED)
            raw = os.pread(dn_fd, info["dn"]["per"], info["dn"]["offset"] + expert * info["dn"]["per"])
            if len(raw) != info["dn"]["per"]:
                raise RuntimeError(f"short down read L{L} e{expert}")
            dn = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(DN_SHAPE)
            blob = make_expert_slot(gu, dn)
            if len(blob) != SLOT_BYTES:
                raise RuntimeError(f"bad slot length {len(blob)}")
            os.pwrite(OUT_FD, blob, slot * SLOT_BYTES)
            os.pwrite(DONE_FD, b"\x01", slot)
            n += 1
    finally:
        os.close(gu_fd)
        os.close(dn_fd)
    return L, s, e, n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="models/hy41-flash/bf16")
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "tensor_manifest.json"))
    ap.add_argument("--listing", default=str(ROOT / "metadata" / "files_modelscope.json"))
    ap.add_argument("--out", default="models/hy41-flash/work/experts.nvfp4.bin")
    ap.add_argument("--done", default="models/hy41-flash/work/experts.nvfp4.done")
    ap.add_argument("--result", default=str(ROOT / "metadata" / "experts_quantized.json"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--skip-hash", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    done_path = Path(args.done)
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = {f["Path"]: f["Size"] for f in json.loads(Path(args.listing).read_text())["Data"]["Files"]}
    layer_map = build_layer_map(Path(args.bf16_dir), Path(args.manifest))

    total_bytes = TOTAL_EXPERTS * SLOT_BYTES
    if out.exists():
        if out.stat().st_size != total_bytes:
            raise SystemExit(f"{out} has unexpected size {out.stat().st_size}, want {total_bytes}")
    else:
        with out.open("wb") as f:
            f.truncate(total_bytes)
    if done_path.exists():
        if done_path.stat().st_size != TOTAL_EXPERTS:
            raise SystemExit("bad done bitmap size")
    else:
        done_path.write_bytes(b"\x00" * TOTAL_EXPERTS)
    done = done_path.read_bytes()
    already = sum(1 for b in done if b)
    log(f"already completed: {already}/{TOTAL_EXPERTS}; slot={SLOT_BYTES} bytes total={total_bytes}")

    pending = set(range(1, LAYERS + 1))
    ctx = mp.get_context("fork")
    while pending:
        ready = [L for L in sorted(pending) if layer_ready(layer_map[L], listing)]
        if not ready:
            if not args.wait:
                raise SystemExit(f"missing source shards; pending layers {sorted(pending)[:10]}")
            log(f"waiting for source shards; pending layers={len(pending)}")
            time.sleep(60)
            continue
        tasks = []
        for L in ready:
            info = layer_map[L]
            for s in range(0, EXPERTS_PER_LAYER, args.chunk):
                tasks.append((L, s, min(s + args.chunk, EXPERTS_PER_LAYER), info))
        log(f"ready layers={ready} tasks={len(tasks)}")
        t0 = time.time()
        completed = 0
        with ctx.Pool(args.workers, initializer=worker_init,
                      initargs=(str(out), str(done_path))) as pool:
            for L, s, e, n, dt in pool.imap_unordered(_process, tasks, chunksize=1):
                completed += n
                log(f"chunk L{L:02d} e{s:03d}-{e-1:03d}: {n} encoded in {dt:.1f}s; new={completed}")
        for L in ready:
            pending.discard(L)
        log(f"batch done in {time.time()-t0:.1f}s; pending={len(pending)}")
        if not args.wait and pending:
            break

    done = done_path.read_bytes()
    cnt = sum(1 for b in done if b)
    log(f"done bitmap {cnt}/{TOTAL_EXPERTS}")
    if cnt != TOTAL_EXPERTS:
        raise SystemExit(f"incomplete: {cnt}/{TOTAL_EXPERTS}")

    # Verify a few slots against the source and record the weight metrics.
    val = []
    for L, e in ((1, 0), (1, 511), (14, 0), (21, 256), (31, 511), (41, 0)):
        info = layer_map[L]
        gu = dn = None
        with open(info["gu"]["path"], "rb") as f:
            f.seek(info["gu"]["offset"] + e * info["gu"]["per"])
            gu = (np.frombuffer(f.read(info["gu"]["per"]), dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(GU_FUSED)
        with open(info["dn"]["path"], "rb") as f:
            f.seek(info["dn"]["offset"] + e * info["dn"]["per"])
            dn = (np.frombuffer(f.read(info["dn"]["per"]), dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(DN_SHAPE)
        slot = (L - 1) * EXPERTS_PER_LAYER + e
        with open(out, "rb") as f:
            f.seek(slot * SLOT_BYTES)
            blob = f.read(SLOT_BYTES)
        rgu, rdn = decode_expert_slot(blob)
        for nm, ref, rec in (("gate_up", gu, rgu), ("down", dn, rdn)):
            ref = ref.astype(np.float64)
            err = float(np.mean((ref - rec.astype(np.float64)) ** 2) / np.mean(ref * ref))
            val.append({"layer": L, "expert": e, "projection": nm, "nrmse": err ** 0.5})
            log(f"validate L{L:02d} e{e:03d} {nm}: nrmse={err**0.5*100:.3f}%")

    sha = None
    if not args.skip_hash:
        import hashlib
        h = hashlib.sha256()
        with open(out, "rb") as f:
            while True:
                b = f.read(16 << 20)
                if not b:
                    break
                h.update(b)
        sha = h.hexdigest()
        log(f"sha256 {sha}")
    manifest = {
        "format": "hy41-experts-nvfp4-ggml-v2-split3",
        "source_tensors": "model.layers.{1..41}.mlp.experts.{gate_up_proj,down_proj}",
        "slot_index": "(layer-1)*512 + expert",
        "layers": LAYERS, "experts_per_layer": EXPERTS_PER_LAYER,
        "total_experts": TOTAL_EXPERTS, "slot_bytes": SLOT_BYTES,
        "layout": "gate|up|down three NVFP4 matrices; HF fused gate_up split by rows: gate=[:1536], up=[1536:]",
        "gate": {"shape": list(GU_SHAPE), "blocks": GU_SHAPE[0]*GU_SHAPE[1]//64,
                 "block_bytes": 36, "bytes": GU_BYTES},
        "up": {"shape": list(UP_SHAPE), "blocks": UP_SHAPE[0]*UP_SHAPE[1]//64,
               "block_bytes": 36, "bytes": UP_BYTES},
        "down": {"shape": list(DN_SHAPE), "blocks": DN_SHAPE[0]*DN_SHAPE[1]//64,
                 "block_bytes": 36, "bytes": DN_BYTES},
        "tail": ["f32 gate_scale", "f32 up_scale", "f32 down_scale", "f32 reserved=0"],
        "nvfp4": {"code": "E2M1", "scale": "UE4M3 per 16 values", "matrix_scale": "f32",
                  "rounding": "Basalt/ModelOpt fp4q_rows (MSE scale search, 25 candidates)"},
        "bytes": total_bytes,
        "bpw": 8.0 * SLOT_BYTES / (GU_SHAPE[0]*GU_SHAPE[1] + UP_SHAPE[0]*UP_SHAPE[1] + DN_SHAPE[0]*DN_SHAPE[1]),
        "sha256": sha, "done": TOTAL_EXPERTS, "validation": val,
        "output": str(out),
        "source_dir": str(args.bf16_dir),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    Path(args.result).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    log(f"wrote {args.result}")


if __name__ == "__main__":
    main()
