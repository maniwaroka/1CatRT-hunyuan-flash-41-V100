# Hy4.1-flash integration for 1CatRT (SM70)

This directory contains the Hy4.1-specific additions of this fork:

| Path | Contents |
|---|---|
| [`docs/USAGE.md`](docs/USAGE.md) | Build, quantize, pack, serve, APIs, 512K recipe, DSH |
| [`docs/QUANTIZATION.md`](docs/QUANTIZATION.md) | Dedicated hybrid quantization model: recipe, formats, scripts, quality |
| [`docs/PRECISION.md`](docs/PRECISION.md) | FP16 / FP8 E4M3 / HQ8-like A Host-KV & L3 precision modes |
| [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) | Benchmarks, methodology, optimizations |
| [`docs/QUALITY.md`](docs/QUALITY.md) | Parity, acceptance, KV fidelity, MTP7 vs MTP0, caveats |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Model mapping and runtime design |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Known limitations and honesty notes |
| [`docs/assets/`](docs/assets/) | SVG charts used in README/Wiki |
| [`quant/`](quant/) | Self-contained quantization toolkit and metadata |
| [`deploy/`](deploy/) | Dockerfile, launch script, DSH provider overlay |

The actual engine implementation lives in the root 1CatRT source tree (`crates/` and `csrc/`);
the Hy4.1-specific files are under `crates/onecat-models/src/hy41_flash/`, `crates/onecat-ops/src/hy41_*`,
`crates/onecat-plan/src/hy41_*`, `crates/onecat-weights/src/pack_hy41*`, `crates/onecat-serve/src/parsers/hy41_tools.rs`,
and `csrc/sm70/kernels/` / `csrc/core/include/onecat/ops_hy41*`.

See the root [README](../README.md) for highlights and the [Wiki](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki)
for the same guides online.
