#!/usr/bin/env python3
"""Sequential, resumable ModelScope downloader with SHA-256 verification.

Downloads a file at a time into an incoming directory, verifies the exact
SHA-256 from the ModelScope file listing, then atomically moves the verified
file into the model directory.  Large files are fetched with aria2c using
segmented HTTP range requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

REPO = "Tencent-Hunyuan/Hy4.1-flash"
ROOT = Path(__file__).resolve().parent
DEFAULT_LISTING = ROOT / "metadata" / "files_modelscope.json"
DEFAULT_DEST = Path("models/hy41-flash/bf16")


def sha256_file(path: Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human(n: float) -> str:
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or u == "TiB":
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TiB"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listing", default=str(DEFAULT_LISTING))
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--incoming", default=None)
    ap.add_argument("--jobs", type=int, default=1,
                    help="aria2c connections per file (split into this many segments)")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--only-small", action="store_true",
                    help="download only files smaller than 1 GiB")
    ap.add_argument("--state", default=str(ROOT / "metadata" / "download_state.json"))
    ap.add_argument("--no-hash-existing", action="store_true")
    args = ap.parse_args()

    listing = json.loads(Path(args.listing).read_text())["Data"]["Files"]
    files = [f for f in listing if f["Type"] == "blob"]
    shards = sorted((f for f in files if f["Path"].endswith(".safetensors")),
                    key=lambda x: x["Path"])
    others = sorted((f for f in files if not f["Path"].endswith(".safetensors")),
                    key=lambda x: (x["Size"], x["Path"]))
    if args.only_small:
        ordered = [f for f in files if f["Size"] < 1 << 30]
        ordered.sort(key=lambda x: (x["Size"], x["Path"]))
    else:
        # Metadata/tokenizer first, then shards in order.
        ordered = others + shards

    dest = Path(args.dest)
    incoming = Path(args.incoming) if args.incoming else dest / ".incoming"
    dest.mkdir(parents=True, exist_ok=True)
    incoming.mkdir(parents=True, exist_ok=True)
    total = sum(f["Size"] for f in ordered)
    log(f"files={len(ordered)} total={human(total)} dest={dest}")

    state_path = Path(args.state)
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except Exception:
            state = {}
    done = state.setdefault("done", {})
    state["repo"] = REPO
    state["dest"] = str(dest)

    def save_state() -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        os.replace(tmp, state_path)

    def already_ok(f: dict) -> bool:
        p = dest / f["Path"]
        if not p.is_file() or p.stat().st_size != f["Size"]:
            return False
        rec = done.get(f["Path"])
        if rec and rec.get("sha256") == f["Sha256"] and rec.get("size") == f["Size"]:
            return True
        if args.no_hash_existing:
            return False
        log(f"hashing existing {f['Path']} ({human(f['Size'])})")
        if sha256_file(p) == f["Sha256"]:
            done[f["Path"]] = {"sha256": f["Sha256"], "size": f["Size"],
                               "verified_at": time.time()}
            save_state()
            return True
        log(f"existing file hash mismatch: {f['Path']}")
        return False

    completed = skipped = 0
    for i, f in enumerate(ordered, 1):
        if args.max_files and completed >= args.max_files:
            log("max-files reached")
            break
        path = f["Path"]
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if already_ok(f):
            skipped += 1
            done.setdefault(path, {})
            continue
        rev = f.get("Revision") or "master"
        url = (f"https://www.modelscope.cn/models/{REPO}/resolve/"
               f"{quote(rev, safe='')}/{quote(path, safe='/')}")
        tmp_name = path.replace("/", "__")
        tmp = incoming / tmp_name
        # Remove a stale mismatched file after a failed verification.
        if tmp.exists() and tmp.stat().st_size > f["Size"]:
            tmp.unlink()
        log(f"[{i}/{len(ordered)}] {path} {human(f['Size'])} "
            f"(connections={args.jobs})")
        attempts = 0
        while True:
            attempts += 1
            cmd = [
                "aria2c", "--continue=true",
                f"--max-connection-per-server={args.jobs}",
                f"--split={args.jobs}", "--min-split-size=4M",
                "--file-allocation=none", "--auto-file-renaming=false",
                "--allow-overwrite=false", "--console-log-level=warn",
                "--summary-interval=60", "--download-result=full",
                "--max-tries=8", "--retry-wait=10", "--timeout=60",
                "--header=User-Agent: Mozilla/5.0 (hy41-quant)",
                f"--dir={incoming}", f"--out={tmp_name}", url,
            ]
            rc = subprocess.call(cmd)
            if rc != 0:
                log(f"aria2c rc={rc} attempts={attempts} for {path}")
                if attempts >= 3:
                    save_state()
                    return 2
                time.sleep(30)
                continue
            if not tmp.is_file():
                log(f"aria2c finished but output is missing: {tmp}")
                return 2
            if tmp.stat().st_size != f["Size"]:
                log(f"size mismatch {tmp.name}: {tmp.stat().st_size} != {f['Size']}")
                tmp.unlink(missing_ok=True)
                if attempts >= 3:
                    return 2
                time.sleep(10)
                continue
            log(f"verifying SHA-256 {path} ({human(f['Size'])})")
            got = sha256_file(tmp)
            if got != f["Sha256"]:
                log(f"SHA-256 mismatch {path}: {got} != {f['Sha256']}")
                tmp.unlink(missing_ok=True)
                if attempts >= 3:
                    save_state()
                    return 3
                time.sleep(10)
                continue
            os.replace(tmp, target)
            done[path] = {"sha256": got, "size": f["Size"],
                          "verified_at": time.time(), "revision": f.get("Revision")}
            save_state()
            completed += 1
            log(f"OK {path} ({human(f['Size'])}) "
                f"elapsed={human(time.time() - state.get('started_at', time.time()))}")
            break

    state["started_at"] = state.get("started_at", time.time())
    state["last_check_at"] = time.time()
    state["expected_files"] = len(ordered)
    state["verified_files"] = len([p for p in done if p in {x['Path'] for x in ordered}])
    save_state()
    remaining = total - sum((dest / f["Path"]).stat().st_size
                            for f in ordered if (dest / f["Path"]).exists())
    log(f"done: completed={completed} skipped={skipped} "
        f"verified={state['verified_files']}/{len(ordered)} "
        f"remaining~{human(max(0, remaining))}")
    if state["verified_files"] < len(ordered):
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
