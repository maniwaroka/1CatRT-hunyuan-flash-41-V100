# Hy4.1-Specific Precision Modes — Host-KV and SSD L3

The GPU hot-KV layers and all attention/indexer math always stay **FP16**. Precision modes
change the **authoritative Host-KV / SSD L3 page format** (and therefore capacity, L3 entry
size, and host-read bandwidth) while keeping the fast path lossless for short contexts.

## 1. Modes at a glance

| Mode | CLI | Host/L3 row bytes | Host/L3 page bytes (block=16, 42 layers) | 24 GiB unique capacity | Default |
|---|---|---:|---:|---:|---|
| FP16 | `--kv-codec fp16` | 1,152 B/token | 774,144 B | 33,288 blocks · **532,608 tokens** | **yes** |
| FP8 E4M3 | `--kv-codec fp8` | 576 B/token | 387,072 B | 66,576 blocks · **1,065,216 tokens** | opt-in |
| HQ8-like A | `--kv-codec hq8` (aliases `int8`, `hq8_a`) | 580 B/token | 389,760 B | 66,117 blocks · **1,057,872 tokens** | opt-in |

`fp8` and `hq8` require an active Host-KV tier (`--hicache-gb > 0`); with Host-KV disabled
they are rejected at plan time (GPU-only KV remains FP16). The GPU hot pool stays FP16 for
all modes, and the FP16/FP8/HQ8 L3 caches are fingerprinted separately (legacy entries of a
different format are skipped, never misread).

### Capacity table (shared TP4 dedup slab, exact floor)

| `--hicache-gb` | FP16 | FP8 E4M3 | HQ8-like A |
|---:|---:|---:|---:|
| 6 GiB | 8,322 blk / 133,152 tok | 16,644 / 266,304 | 16,529 / 264,464 |
| **24 GiB** | **33,288 / 532,608** | **66,576 / 1,065,216** | **66,117 / 1,057,872** |
| 48 GiB | 66,576 / 1,065,216 | 133,152 / 2,130,432 | 132,234 / 2,115,744 |

TP4 ranks share one pinned Host-KV slab (dedup), so 24 GiB means 24 GiB total, not 24 GiB
per GPU.

## 2. Format details

### FP16 (default, lossless)
- Authoritative page: `[42 layers][16 tokens][576 F16]` = **774,144 B**.
- L3 100K entry ≈4.91 GB (KV) + IndexPool state; 512K entry ≈25.77 GB (KV+state).
- Host-KV has zero quantization drift; best fidelity, largest memory/L3 footprint.

### FP8 E4M3 (`--kv-codec fp8`)
- Per-token latent page: 576 FP8 E4M3 values (static scale 1.0, clamp ±448, RNE, signed
  zero preserved); no scale tensor. Row 576 B, layer block 9,216 B, page **387,072 B**
  (half of FP16).
- Determinism invariant: scatter/mirror writes `dequant(quant(FP16))` into hot rows, so a hot
  hit and a host hit expose bitwise-identical values.
- L3 100K entry ≈**2.50 GB**; 512K ≈12.68 GB; 1M ≈25.37 GB.
- Fast path (<768 blocks = 12,288 tokens) never touches FP8 pages and is exact FP16.

### HQ8-like A (`--kv-codec hq8`)
- Per token: 512 `cmpr` values + 64 `kpe` values, each part symmetric int8 (`[-127,127]`)
  with its own FP16 scale (`max_abs/127`, FP16-rounded; zero part → zero codes/scales); no
  WHT. Logical 580 B/token; layer block 9,280 B at block16; page **389,760 B**.
- Same `dequant(quant(FP16))` hot-mirror invariant as FP8.
- L3 100K entry ≈**2.512 GB**; 512K ≈12.77 GB; 1M ≈25.54 GB.
- Better numerical fidelity than FP8 (two FP16 scales + separate cmpr/kpe) at ~0.7% fewer
  blocks; slightly slower than FP8 on host gather because of the extra scale handling.

## 3. Accuracy vs FP16

Measured with the MTP7 accuracy matrix and long-context probes (see [Quality](QUALITY.md) for
protocols and exact tokens):

| Check | FP8 | HQ8-like A |
|---|---|---|
| Clean fast path (p2/p3/pchat, L2049/L4096/L8192, 2K control, image224) | **6/6 bit-identical Δlp 0** | **6/6 bit-identical Δlp 0** |
| L16384 (overflow) | tokens equal; max Δlp 1.34e-3 | tokens equal; max Δlp 2.1e-4 |
| L61439 (overflow) | tokens equal; max Δlp 7.1e-5 | tokens equal; max Δlp 4.6e-5 |
| 100K needle recall (d10/d50/d90 + 2K control) | recall true all; d90 tokens equal (Δlp mean .031, max .457) | recall true all |
| Near-tie / continuation flips (20-probe matrix) | 168 total (7 near-tie / 40 hard / 121 out-of-top20) | **91 total** (5 / 13 / 73) |
| 100K random needles | d10 16/24 flips; d50 13 flips; first flips are near-ties | better, but d10/d50/d90 can still flip at low margins; not lossless |

**Takeaway:** FP8/HQ8 are **opt-in capacity modes**; both preserve tokens on the clean fast
path and on all long prompts without near-tie margins, but they can flip decisions on hard
random needle prompts. HQ8 is the higher-fidelity option; FP16 remains the default for
accuracy-critical work. Full margins and per-probe classification are in [Quality](QUALITY.md).

## 4. Performance advantages

- **~2× context capacity** at the same pinned host RAM (24 GiB: 532,608 → 1,065,216 tokens
  FP8 / 1,057,872 HQ8). 48 GiB FP16 reaches 1,065,216 tokens.
- **~2× smaller L3 entries**: 100K entry 4.91 GB (FP16) → 2.50 GB (FP8) / 2.51 GB (HQ8);
  512K 25.77 GB → 12.68 GB (FP8) / 12.77 GB (HQ8). The 64 GiB L3 budget holds ~2× as many
  long-context entries or one 1M entry (~25.4 GB).
- **Faster host paths**: FP8 halves host bytes read per token; in the 100K probe, FP8 L3
  restore was 43% faster than FP16 (4.69 s vs 8.20 s) and long-prompt cold times improved:
  L16384 8.12→6.81 s, L61439 26.68→23.81 s, 100K needles 58.15→53.42 s. Decode rounds averaged
  ~72.0 ms vs 79.8 ms (~10% faster) for FP8 in one 100K sample (MTP acceptance is
  data-dependent, so end-to-end TPOT can vary).
- **HQ8 trade-off**: prefill latency in the 100K matrix was 59.0 s vs FP16 55.3 s and FP8
  53.4 s (quantization overhead), while still delivering ~2× capacity and very low logprob
  drift (≤2.1e-4 on L16384).

## 5. How to enable

```bash
# FP8 Host-KV/L3, 1M-token capacity at 24 GiB host RAM
KV_CODEC=fp8 HICACHE_GB=24 bash hy41/deploy/run_hy41_service.sh

# HQ8-like A Host-KV/L3 (higher fidelity than FP8, 2x capacity)
KV_CODEC=hq8 HICACHE_GB=24 bash hy41/deploy/run_hy41_service.sh

# 1M context using FP16 with 48 GiB pinned host RAM
HICACHE_GB=48 MAX_CONTEXT=1048576 bash hy41/deploy/run_hy41_service.sh
```

Notes:
- Use a fresh/clean `L3_DIR` when switching codecs (or let the engine skip incompatible
  entries; entries are fingerprinted by page bytes + codec).
- 512K/1M startup was verified; full long-form 1M prefill latency is still large and not a
  routine serving configuration.
- Keep the FP16 default when exact near-tie behavior matters most.

## 6. Why the hot path stays FP16

V100 has no FP8 tensor cores. Keeping hot KV and attention in FP16 preserves kernel
correctness, avoids dequantization on every attention step, and guarantees the clean fast
path is bit-identical to FP16. Only authoritative host/L3 pages are compressed, which is
where the long-context memory bottleneck lives. This is why FP8/HQ8 can double capacity
with small or zero drift on normal prompts instead of degrading all attention math.
