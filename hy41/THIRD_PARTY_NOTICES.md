# Third-party notices

This project is a fork of **1CatAI/1CatRT** (v2.1.0). The upstream engine, its
documentation, and this fork's additions are distributed under the **MIT + NO CLAUDE
License (MITNC-1.0)**; see the repository root `LICENSE` and `NOTICE` for the full terms
and upstream third-party attributions (including Apache-2.0 components). Those upstream
notices apply to all upstream code retained in this fork.

Additional notes for material added or used by the Hy4.1 integration:

- **Hy4.1-flash model and weights**: developed by Tencent-Hunyuan. The model weights are
  not included in this repository. The copy of the model license in
  `hy41/quant/model_meta/LICENSE` is provided for reference; any use of the model or
  derived weights is subject to the model publisher's license.
- **NumPy**: the reference quantization scripts import NumPy (BSD-3-Clause). It is a
  runtime dependency of the offline quantization scripts only, not of the 1CatRT engine.
- **Outfit font / Strata Web UI assets**: not included in this repository's public tree.
  The root README and docs use no external web fonts; SVG charts use system font stacks.
- **CUDA toolkit / NVIDIA base images**: used for building/running kernels; subject to
  NVIDIA's license terms. The default `Dockerfile.hy41` references NVIDIA's public CUDA
  runtime image.
- **DeepSeek Harness (DSH)**: the optional provider overlay is a configuration snippet
  for DSH; DSH itself is not bundled here.

If you redistribute a built Docker image or the quantized model pack, retain the upstream
`LICENSE`/`NOTICE`/`LICENSES` files and the Hy4.1 model license as appropriate.
