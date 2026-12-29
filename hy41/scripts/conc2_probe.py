#!/usr/bin/env python3
"""Two-request concurrency probe for Hy4.1 1CatRT serving (1P1D + 2P).

Measures streaming TTFT/TPOT per request, decode stalls across a concurrent prefill,
and checks greedy determinism against solo-reference outputs.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER = Path("/mnt/pm1725b/models/hy41-flash/hybrid/tokenizer.json")
_enc = Tokenizer.from_file(str(TOKENIZER))


def make_prompt(tag: str, target_tokens: int) -> str:
    """Deterministic prose prompt whose token count is close to target_tokens (O(N))."""
    words = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon phi chi psi omega "
        "cobalt granite harbor lattice meadow nebula orchard prism quartz river "
        "saffron timber umber velvet willow xenon yarrow zircon"
    ).split()
    tag_text = f"[{tag}]"
    n_words = max(1, int(target_tokens * 1.45))

    def build(n: int) -> str:
        seq = (words * (n // len(words) + 2))[:n]
        return tag_text + " " + " ".join(seq)

    text = build(n_words)
    toks = len(_enc.encode(text, add_special_tokens=False).ids)
    if toks > 0:
        n_words = max(1, int(n_words * target_tokens / toks))
        text = build(n_words)
    # finish with a few single-word appends if still short (rare after ratio)
    extra = 0
    while len(_enc.encode(text, add_special_tokens=False).ids) < target_tokens and extra < 64:
        extra += 1
        text = build(n_words + extra)
    return text


def stream_post(base: str, payload: dict, timeout: float = 1800.0, on_first=None) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        base + "/v1/completions",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.perf_counter()
    events = []
    first = None
    content_times = []
    text_parts = []
    usage = None
    finish = None
    err = None
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            try:
                obj = json.loads(s)
            except Exception:
                continue
            t = time.perf_counter() - t0
            events.append(t)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                txt = ch.get("text") or ""
                if txt:
                    if first is None:
                        first = t
                        if on_first is not None:
                            on_first()
                    content_times.append(t)
                    text_parts.append(txt)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    total = time.perf_counter() - t0
    gaps = [b - a for a, b in zip(content_times, content_times[1:])]
    return {
        "ok": err is None,
        "error": err,
        "t0": t0,
        "ttft": first,
        "total": total,
        "tpot": (content_times[-1] - content_times[0]) / (len(content_times) - 1)
        if len(content_times) > 1 else None,
        "max_gap": max(gaps) if gaps else None,
        "n_chunks": len(content_times),
        "text": "".join(text_parts),
        "usage": usage,
        "finish": finish,
        "content_times": content_times,
    }


def run_solo(base: str, prompt: str, max_tokens: int, ignore_eos: bool = False, on_first=None) -> dict:
    return stream_post(base, {
        "model": "hybrid",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }, on_first=on_first)


def run_pair(base: str, reqs: list[dict]) -> list[dict]:
    barrier = threading.Barrier(len(reqs))
    def one(p: dict) -> dict:
        barrier.wait()
        return stream_post(base, p)
    with ThreadPoolExecutor(max_workers=len(reqs)) as ex:
        return list(ex.map(one, reqs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18001")
    ap.add_argument("--mode", choices=["2p", "1p1d"], required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="")
    ap.add_argument("--short-tokens", type=int, default=2500)
    ap.add_argument("--long-tokens", type=int, default=3000)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--delay-s", type=float, default=0.25)
    args = ap.parse_args()
    base = args.base
    out = {"mode": args.mode, "tag": args.tag, "args": vars(args), "results": []}

    if args.mode == "2p":
        pc = make_prompt(f"{args.tag}-C", args.long_tokens)
        pd = make_prompt(f"{args.tag}-D", args.long_tokens + 137)
        pay_c = {"model": "hybrid", "prompt": pc, "max_tokens": args.max_tokens,
                 "temperature": 0, "stream": True,
                 "stream_options": {"include_usage": True}}
        pay_d = {"model": "hybrid", "prompt": pd, "max_tokens": args.max_tokens,
                 "temperature": 0, "stream": True,
                 "stream_options": {"include_usage": True}}
        res = run_pair(base, [pay_c, pay_d])
        out["results"] = res
        # Solo runs after the pair (same prompts, prefix-cache warm) for determinism check.
        solo_c = run_solo(base, pc, args.max_tokens)
        solo_d = run_solo(base, pd, args.max_tokens)
        out["solo"] = [solo_c, solo_d]
        def fmt(r):
            ttft = r.get("ttft")
            return (f"ttft={(ttft if ttft is not None else float('nan')):.3f}s "
                    f"total={r['total']:.3f}s tpot={r['tpot']} usage={r['usage']} err={r['error']}")
        print("[2P] C", fmt(res[0]))
        print("[2P] D", fmt(res[1]))
        print(f"[solo] C {fmt(solo_c)} same={solo_c['text']==res[0]['text']}; "
              f"D {fmt(solo_d)} same={solo_d['text']==res[1]['text']}")
        print("C text:", repr(res[0]["text"][:80]))
        print("D text:", repr(res[1]["text"][:80]))
    else:
        # 1P1D: A decodes continuously (ignore_eos), B performs a long cold prefill
        # after A's first token arrives.
        short_prompt = make_prompt(f"{args.tag}-D-A", args.short_tokens // 8)
        long_prompt = make_prompt(f"{args.tag}-D-B", args.long_tokens)
        # Baseline A solo (same prompt, ignore_eos, full decode)
        base_res = run_solo(base, short_prompt, args.decode_tokens, ignore_eos=True)
        print(f"[1P1D solo A] ttft={base_res['ttft']:.3f}s tpot={base_res['tpot']:.4f}s "
              f"max_gap={base_res['max_gap']:.4f}s n={base_res['n_chunks']} "
              f"usage={base_res['usage']}")
        # Run A streaming in a thread; wait for its first content event, then submit B.
        first_evt = threading.Event()
        result_a: dict = {}
        def run_a():
            result_a.update(
                run_solo(base, short_prompt, args.decode_tokens, ignore_eos=True,
                         on_first=first_evt.set)
            )
        def run_b_after():
            if not first_evt.wait(60):
                raise RuntimeError("A did not produce a first token within 60s")
            time.sleep(args.delay_s)
            return run_solo(base, long_prompt, args.max_tokens)
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(run_a)
            fb = ex.submit(run_b_after)
            b = fb.result()
            fa.result()
            a = result_a
        out["decode"] = a
        out["prefill"] = b
        out["solo_decode"] = base_res
        # compare text determinism for A
        same = a["text"] == base_res["text"]
        print(f"[1P1D] A ttft={a['ttft']:.3f}s tpot={a['tpot']:.4f}s "
              f"max_gap={a['max_gap']:.4f}s n={a['n_chunks']} same_as_solo={same} err={a['error']}")
        print(f"[1P1D] B ttft={b['ttft']:.3f}s total={b['total']:.3f}s "
              f"usage={b['usage']} err={b['error']}")
        if not same:
            # find first differing char
            i = 0
            while i < min(len(a["text"]), len(base_res["text"])) and a["text"][i] == base_res["text"][i]:
                i += 1
            print(f"  A diverges at char {i}: solo={base_res['text'][i:i+60]!r} conc={a['text'][i:i+60]!r}")
        print("B text:", repr(b["text"][:80]))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
