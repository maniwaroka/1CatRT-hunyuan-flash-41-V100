# Quality & Reliability — Hy4.1-flash on 1CatRT

<img src="assets/quality.svg" alt="Quality dashboard" width="100%">

This page records the correctness, parity, and reliability checks performed for the
integrated service, including **known caveats**. The goal is not to claim perfect
bit-equality with a BF16 model (the quantization is lossy by design) but to make every
failure mode visible and bounded.

## 1. Verification layers

1. **Build/test gates**: Rust unit tests for Hy4.1 model layer; CTest ABI layout, Hy4.1
   kernels, Host-KV FP16/FP8/HQ8, vision, indexer; `audit-ptx --strict` on kernel PTX
   (register/spill limits). Latest reported results:
   - `cargo test --release --locked -p onecat-models --lib hy41_flash`: **26 passed, 1 ignored**.
   - Selected CTest (`test_abi_layout`, `test_hy41*`, `test_tiered_kv`,
     `test_prefix_numerics`): **12/12 passed**.
   - Earlier interface milestone: `onecat-serve --lib` **407 passed**.
2. **Model-level reference parity**: prompts p2/p3/pchat (short), L2049/L4096/L8192 (long),
   images (image224, image96, image+long-text, image+needle), 100K corpus + needles.
3. **Integrated acceptance**: a 52-check script exercising health/capacity, short, long,
   vision, 100K cache/prefix/needles, and MTP parity; plus a restart run comparing
   pre/post signatures.
4. **Precision-mode matrices**: FP8/HQ8 vs FP16 and MTP7 vs MTP0 on 20 probes each.
5. **Quantization probes**: small teacher-forced PPL/KL/top-1 and 12-row multiple-choice
   sanity (see [Quantization](QUANTIZATION.md)).

## 2. Reference parity (FP16, MTP7)

| Prompt | Expected / observed | Checks |
|---|---|---|
| p2 | 32 greedy tokens match reference | top-1 match; top-5 set 5/5; repeat exact; ref top1 logprob Δ **−0.0756 nats** |
| p3 | 32 greedy tokens match reference | top-1 match; top-5 set 5/5; repeat exact; ref top1 logprob Δ **−0.1679 nats** |
| pchat | 32 greedy tokens match reference | top-1 match; top-5 set 5/5; repeat exact; ref top1 logprob Δ **+0.00066 nats** |
| L2049 | `[994,1869,626,994,1869,626,994,1869]` | repeat exact |
| L4096 | `[407,21078,2401,79589,2470,9896,601,3063]` | repeat exact (documented prefix provenance can also yield token 503 on a different cache path; not asserted here) |
| L8192 | `[16465,29761,35459,33969,39696,52513,46521,37716]` | repeat exact |
| image224 (prompt 89) | IDs `[50,65737,120025]` → `Squares` | repeat exact, prompt count checked |
| image96 (prompt 41) | IDs `[9831,5413,120025]` → `Checkered` | repeat exact |
| image + long text (2882) | `Squares` | repeat IDs exact; logprob drift 0.011 nats under prefix-cache replay (repeat tolerance 0.02) |
| image + needle (2320) | code `47-ALPHA-19` | repeat exact |
| 100K corpus | 16-token greedy expected sequence; cold vs repeat | **repeat bit-exact**; 99,984 cached; stream TTFT 0.864 s / TPOT 18.21 ms |
| 100K prefix extension | corpus + first 8 generated IDs | tokens exact; logprob Δ **0.0** (MTP7) |
| 100K needles d10/d50/d90 + 2K control | top-1 expected token; recall `47-ALPHA-19` | all recall true; repeats exact |

The final integrated acceptance run passed **52/52** checks on the final build with a fresh
L3 directory. (The reference-top20 expectations were saved from a layer-streamed PyTorch
reference run; raw logit snapshots are not distributed in this repository due to size.)

## 3. L3 restart and prefix cache

- Service restarted with the same L3 directory; **52/52 checks passed** on post-restart.
- 100K corpus L3 hit restored 99,984 cached tokens and completed in **9.04 s** (cold page
  cache; warm page cache earlier ≈4.3 s).
- Pre vs post restart signatures: **16/16 token ID sequences identical**.
- Logprobs identical on 13/16; three probes differ by small amounts due to prefix-cache
  replay forward geometry:
  - image_longtext: max Δlp **0.0111**
  - image_needle: max Δlp **0.00003**
  - 2K needle control: max Δlp **0.0647**
- Root cause: restoring/replaying a prefix changes the number of tokens processed in the
  next forward pass (M geometry), causing tiny FP accumulation differences. Token IDs remain
  stable on these probes. This is documented in [Limitations](LIMITATIONS.md).

## 4. MTP7 vs MTP0 parity

Each mode was run with the same final binary and fresh L3, on 16 signature probes.

- **Token IDs identical on 15/16**:
  - short p2/p3/pchat (32 tokens), L2049/L4096/L8192, image224/image96/image_longtext/
    image_needle, 100K corpus (16), prefix extension (8), needles d50/d90 (24), 2K control.
- **One continuation flip**: `100K needle d10`, position 8 (after both correctly produced
  `47-ALPHA-19` + newline):
  - MTP7 chose token 198 at logprob −0.9838 (runner-up 24765 at −1.1713; margin 0.188 nats)
  - MTP0 chose token 24765 at −1.0243 (runner-up 198 at −1.1336; margin 0.109 nats)
  - Both recall the code; this is a near-tie continuation difference, not a retrieval failure.
- Max logprob |Δ| (MTP7 vs MTP0): p2 0.221, p3 0.016, pchat 0.069, L2049 0.429,
  L4096 0.103, L8192 0.085, image224 0.0004, image96 0.0064, image_longtext 0.0006,
  image_needle 0.00001, 100K corpus 0.071, prefix ext 0.110, needle d10 0.678 (near-tie),
  d50 0.064, d90 0.100, 2K control 0.048.
- **MTP0 integrated acceptance**: **51/52**; the remaining check
  `100k_prefix_ext_lp_delta` is **0.0962 nats > 0.05** threshold, while token IDs are exact.
  Cause: the extension prompt is prefetched with M=24 tokens while the cold run generated
  those continuation tokens with M=1 decode steps; M geometry shifts the logits slightly.
  MTP7 path measured Δ0.0 on the same check.
- An earlier MTP0 crash (`attention key count 100008 out of capacity 65536`) on 100K
  prefix-extension was fixed by changing segmented-prefill gating to `q_len > 1`; all MTP0
  recall/repeat checks now pass (except the logprob-delta gate above).

## 5. KV precision fidelity

From the MTP7 FP8/HQ8-vs-FP16 matrices:

| Probe group | FP8 E4M3 | HQ8-like A |
|---|---|---|
| Clean fast path p2/p3/pchat/L2049/L4096/L8192/2K control/image224 (6 anchors) | bit-identical Δlp 0 | bit-identical Δlp 0 |
| L16384 | IDs equal; max Δlp 1.34e-3 | IDs equal; max Δlp 2.1e-4 |
| L61439 | IDs equal; max Δlp 7.1e-5 | IDs equal; max Δlp 4.6e-5 |
| 100K needles d10/d50/d90 | recall true; d90 IDs equal; d10/d50 can flip at near-ties | recall true; d10/d50/d90 can flip on hard margins |
| Total token flips over 20-probe matrix | 168 (near 7 / hard 40 / out-top20 121) | **91** (near 5 / hard 13 / out-top20 73) |
| Determinism (within mode, cold vs repeat/hit) | bit-identical | bit-identical |

Interpretation: FP8/HQ8 preserve the reference behavior on normal prompts and the clean
fast path; they can change near-tie decisions on long random needle prompts. **FP16 is the
default and the recommended mode when exact edge behavior matters**; choose FP8 for maximum
speed/capacity and HQ8 for a better accuracy/capacity balance.

## 6. Failure-mode checks

- **NaN/Inf/degenerate output**: none observed in p2/p3/pchat, long prompts, images, 100K
  corpus/needles across final acceptance and parity runs (greedy repeats and expected token
  sequences matched).
- **Context limits**: requests over capacity are rejected with explicit
  `context_length_exceeded` in development/startup probes (512K config effective max context
  524,288; 100K config tested +1 rejection).
- **Cache compatibility**: L3 entries are fingerprinted by KV page bytes and codec; switching
  FP16/FP8/HQ8 skips legacy entries and falls back to cold computation instead of misreading.
- **Corruption**: L3 entries carry checksums; a corrupted entry triggers validate failure
  and exact cold fallback + re-save (validated in earlier L3 e2e tests).
- **MTP7 + vision**: works (no 503) on the final build; image outputs verified.

## 7. What is not verified

- No full 512K-token prompt prefill/accuracy run (only capacity, startup, short smoke).
- Quantization probes are small (4 short texts + 12 MC rows); not a substitute for official
  MMLU/GPQA/MMMU-Pro/long-context benchmarks.
- Full model-level logits comparison against BF16 source is not included because the BF16
  source was deleted after building the hybrid pack; parity is against the quant reference.
- MTP7 vs MTP0 was validated on 16 probes, not an exhaustive sweep; near-ties can differ.
