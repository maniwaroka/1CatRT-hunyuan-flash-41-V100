# Limitations & Known Caveats

This fork is an engineering integration optimized for a specific hardware/software target.
Be aware of the following before deploying or citing results:

## Performance
- **512K context** capacity, startup, and short smoke are verified; a real 512K-token prompt
  prefill was **not** benchmarked. Expect lengthy prefill for very long prompts.
- **100K prefill** margin is modest (2,514 tok/s ≈ 39.77 s in the packed benchmark); small
  run-to-run variation can dip around the target. 16K–32K and decode have larger margins.
- Benchmarks use 4× V100-SXM3-32GB with TP4, batch 1, FP16 KV, MTP7, cold prefix. Different
  hardware, pack variants, NUMA placement, or workloads will differ. Multi-NUMA hosts can
  need explicit host-memory NUMA pinning for stable all-reduce throughput.
- CUDA graphs are not enabled for Hy4.1 on SM70; `--no-cudagraph` is the tested path.
- 1M-token context is a capacity/startup feature (with 48 GiB FP16 or 24 GiB FP8/HQ8); not
  a validated long-form interactive workload.

## Accuracy / precision
- The quantized hybrid pack is **lossy** by design: NVFP4 experts (8.12% weight NRMSE),
  HQ8-32M dense (0.508% NRMSE), int8 Engram (0.627% NRMSE). Quality probes are small; do
  not treat them as a full benchmark and do not compare directly to official full-suite
  numbers.
- Quantization error grows on harder/longer text (top-1 agreement 74% on the hardest of
  four short probe texts).
- **FP16 KV is the lossless default.** FP8 E4M3 and HQ8-like A are opt-in capacity modes;
  they can flip near-tie decisions on hard long prompts. HQ8 has fewer flips than FP8.
- **Prefix-cache replay** can produce small logprob differences (≤~0.1 nats) while token
  IDs stay exact; MTP0 100K prefix-extension measured 0.096 nats vs a strict 0.05 gate.
- **MTP7 vs MTP0** near-tie flips are expected; one continuation difference at a ~0.1–0.2
  nat margin was observed after a correct needle recall. MTP7 does not guarantee identical
  outputs to MTP0 on every prompt.

## Serving / compatibility
- Hy4.1 support is exposed through 1CatRT's Hy4.1 runner/ABI; it is not upstream-aware.
- The pack is a custom format (`.1cw` conversion required); 160 GB weights are not included
  in this repository. Model/weight licensing is separate from the engine license.
- The `hy41` OpenAI interface normalizes reasoning/tools/vision for Hy4.1; very unusual
  prompt/tool schemas may need review. Reasoning quality/language behavior is a property of
  the underlying model and its chat template.
- Full 512K prompts in OpenAI clients require long HTTP/SSE timeouts; DSH overlay sets a
  1-hour idle timeout, but generic clients may time out earlier.
- Only Linux x86_64 + NVIDIA V100 (SM70) with CUDA 12.8 is validated here. SM86/other
  upstream 1CatRT targets are untouched.

## Testing scope
- Reliability evidence focuses on p2/p3/pchat, long 2K–100K contexts, images/needles,
  prefix/L3 restart, and KV precision matrices. It is not an exhaustive fuzz/safety audit.
- Reference raw logits are not distributed; saved reference top-20 expectations and probe
  protocols are summarized in [QUALITY.md](QUALITY.md).
- No full 512K prefill, no large public benchmark suite (MMLU/GPQA/MMMU-Pro/etc.), and no
  multi-user concurrency/load test beyond batch-1 service validation.
