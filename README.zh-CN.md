<div align="center">

# Hy4.1-flash on 1CatRT — Volta 版

**在 4× Tesla V100 (SM70) 上原生运行 Hy4.1-flash：160 GB 专用混合精度模型、512K 上下文、MTP7 投机解码、视觉与 OpenAI 兼容服务。**

[![1CatRT Fork](https://img.shields.io/badge/fork-1CatAI%2F1CatRT-1a7f37?style=flat-square)](https://github.com/1CatAI/1CatRT)
[![Model](https://img.shields.io/badge/model-Tencent--Hunyuan%2FHy4.1--flash-7c3aed?style=flat-square)](https://github.com/Tencent-Hunyuan/Hy4.1-flash)
[![GPU](https://img.shields.io/badge/hardware-4%C3%97%20Tesla%20V100%2032GB-3d6b0b?style=flat-square&logo=nvidia&logoColor=white)](#性能)
[![Context](https://img.shields.io/badge/context-512K%20tokens-0d9488?style=flat-square)](#长上下文)
[![License](https://img.shields.io/badge/license-MITNC--1.0-b42318?style=flat-square)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Wiki](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki) · [文档](hy41/docs/) · [上游 1CatRT](https://github.com/1CatAI/1CatRT)

</div>

> **本 fork 的增量：** 在 1CatRT v2.1.0 中完整接入 **Tencent-Hunyuan/Hy4.1-flash**（SM70）：
> 专用**混合精度量化模型**（NVFP4 路由专家、HQ8-32M 稠密投影、int8 Engram、其余原精度）、
> **Hy4.1 专用精度模式**（FP16 / FP8 E4M3 / HQ8-like A Host-KV 与 SSD L3 缓存）、
> IndexPool 稀疏注意力、iHC、Engram、视觉（ViT + 3D MRoPE）、DFly 2.1 MTP7、
> OpenAI 兼容推理/工具解析，以及调优后的 **512K 上下文**生产配置。

## 核心结果

| | 结果 |
|---|---|
| **Prefill** | 4× V100-32GB 上 2K–100K 全档 **2,514–3,228 tok/s**（100K：**39.77 s / 2,514 tok/s**） |
| **Decode（MTP7）** | 8K–100K 全档 **88.9–120.7 tok/s**（100K：**11.25 ms/token / 88.9 tok/s**） |
| **上下文** | 生产 **512K**；24 GiB 固定 Host-RAM 下 **532,608 token** KV 容量（FP16） |
| **模型体积** | 混合精度包 **160.1 GB**，相比 BF16 源 **440.5 GB** 减少 **63.7%** |
| **质量** | MTP7 集成验收 **52/52**；L3 重启 token 签名 **16/16 一致**；p2/p3/pchat 参考对齐与 100K needle 召回全部通过 |
| **服务接口** | OpenAI `/v1/chat/completions`（流式/非流式）、`reasoning_content` 拆分、Hy4.1 原生工具调用、图像输入、DSH provider 配置 |

## 性能

<img src="hy41/docs/assets/performance.svg" alt="4× Tesla V100 上 Hy4.1-flash 的 prefill 与 MTP7 decode 吞吐" width="100%">

测试条件：**4× Tesla V100-SXM3-32GB (SM70)**、TP4、MTP7、FP16 KV、batch=1、冷前缀、`onecat bench`。
基线为 1CatRT v2.1.0 + 初始 Hy4.1 集成；最终版加入 tiled 融合 indexer、增量 prefix snapshot、
动态 hot-KV 池与调优启动参数。方法与完整数据见 [性能文档](hy41/docs/PERFORMANCE.md) 与
[Wiki › Performance](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Performance)。

| 上下文 tokens | Prefill 基线 → 最终 | Decode 基线 → 最终 |
|---:|---:|---:|
| 2,048 | 3,046 → 3,013 tok/s | 113.0 → **117.2 tok/s** |
| 4,096 | 3,109 → 3,082 tok/s | 112.3 → **114.4 tok/s** |
| 8,192 | 3,137 → **3,228 tok/s** | 118.0 → **120.7 tok/s** |
| 16,384 | 2,992 → **3,130 tok/s** | 101.9 → **107.0 tok/s** |
| 32,768 | 2,602 → **2,766 tok/s** | 95.7 → **103.7 tok/s** |
| 100,000 | 2,252 → **2,514 tok/s** | 74.2 → **88.9 tok/s** |

长上下文：100K L3 重启缓存命中 **9.04 s**（冷页缓存；热页缓存约 4.3 s）；100K 进程内 prefix 重用
**1.15 s**（缓存 99984 tokens）；**512K** 上下文服务 43.5 s 启动完成、KV 容量 532,608 tokens。
完整 512K 长 prompt 的 prefill 耗时尚未做基准测试，仅验证了容量、启动与短请求。

## 质量

<img src="hy41/docs/assets/quality.svg" alt="质量面板：验收项、量化误差、困惑度探针与已知边界" width="100%">

- **参考对齐**：p2/p3/pchat 贪心 token 与参考一致，top-5 集合 5/5，重复逐 bit 一致；logprob 相对参考最大偏差约 −0.076 / −0.168 / +0.001 nats。
- **长上下文与召回**：L2049/L4096/L8192 期望续写完全一致；100K needle d10/d50/d90 均正确召回
  `47-ALPHA-19`；重复一致；无 NaN、无退化文本。
- **视觉**：image224 → “Squares”，image96 → “Checkered”，长文本图像 needle → `47-ALPHA-19`；重复一致。
- **L3 重启**：52/52 检查通过，**16/16 token 签名一致**；3 个探针存在 ≤0.065 nats 的前缀缓存重放
  几何小漂移（token 均一致）。
- **MTP7 vs MTP0**：**15/16** 探针 token 完全一致；唯一差异发生在两侧都正确回答 needle 之后的一个
  near-tie 续写 token（margin 约 0.1–0.2 nats）。完整边界见 [质量文档](hy41/docs/QUALITY.md) 与
  [Wiki › Quality](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quality)。

## 专用量化模型与专用精度（重点）

> **本仓库最重要的两项工程：160 GB 专用混合精度模型的制作方法，以及 Hy4.1 专用 KV 精度模式的优势。**

<img src="hy41/docs/assets/quantization.svg" alt="混合精度包体积对比与各 KV 精度容量" width="100%">

### 1. 专用混合精度模型（`160.1 GB`，比 BF16 小 63.7%）

| 组件 | 精度 | bpw | 说明 |
|---|---|---:|---|
| 路由专家（41 层 × 512） | **NVFP4**（E2M1 + 每 16 值 UE4M3 scale + fp32 矩阵 scale，gate/up/down 三矩阵） | 4.50 | 与 GGML type-40 块布局兼容；采样权重 NRMSE 8.12% |
| 稠密投影（517 个张量） | **HQ8-32M**（`HQ8PACK1`：WHT-32 旋转 + int8 + 每 32 值 fp16 scale + MSE scale 搜索） | 8.50 | 权重 NRMSE 0.508%；SM70 原生 HQ8 kernel，不物化 F16 权重 |
| Engram 表（4 层） | **逐行 int8** + fp32 scale | 8.33 | 100 B/行；行 NRMSE 0.627% |
| Router / embedding / vision / DFly / norms | **BF16 / F32** | 原精度 | 逐字节保留 |

小样本参考探针（4 段短文本 teacher-forcing，BF16 vs 混合精度）：PPL 90.16 → 95.11（+5.5%），
KL 0.102 nats，top-1 一致率 84.0%；12 行选择题探针选择一致率 **12/12**。这是快速 sanity 探针而非完整
基准，协议与限制已如实记录。

**制作方法** → [量化指南](hy41/docs/QUANTIZATION.md) · [Wiki › Quantized Model](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quantized-Model)

### 2. Hy4.1 专用精度模式

| 精度模式 | Host-KV / L3 权威页格式 | 24 GiB 容量 | 与 FP16 精度对比（干净 fast path） | 性能优势 |
|---|---|---:|---|---|
| **FP16**（默认） | 774,144 B/page | 33,288 blocks · **532,608 tokens** | 基准（无损） | 生产 512K 配置 |
| **FP8 E4M3**（`--kv-codec fp8`） | 387,072 B/page，静态 scale 1.0 | 66,576 blocks · **1,065,216 tokens** | 6/6 探针逐 bit 一致；溢出 L16384/L61439 token 一致（max Δlp 1.3e-3 / 7.1e-5） | Host-KV 容量翻倍；100K L3 条目 4.91→**2.50 GB**；主机读取减半使 decode round 约快 10% |
| **HQ8-like A**（`--kv-codec hq8`） | 389,760 B/page（cmpr/kpe int8 + 2× fp16 scale） | 66,117 blocks · **1,057,872 tokens** | 6/6 探针逐 bit 一致；L16384 max Δlp 2.1e-4；near-tie flip 少于 FP8（91 vs 168） | 与 FP8 同级的 2× 容量、更高保真；100K L3 条目 **2.51 GB**；512K/1M 启动已验证 |

核心优势：GPU 热层与注意力计算保持 FP16，仅把 Host-KV/L3 的权威页改为更紧凑格式，即可在相同
Host RAM 下获得 **约 2× 上下文容量** 与 **约 2× 更小的 L3 条目**；planner 会自动限制 prefill chunk
（100K→4096、512K→2048、1M→1024）控制临时显存。HQ8-like A 速度略慢于 FP8 但精度更好；FP16 默认
保持无损。详见 [精度文档](hy41/docs/PRECISION.md) 与
[Wiki › Precision Modes](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Precision-Modes)。

## 功能特性

- **Hy4.1-flash 原生模型**：42 层（12 层 DSA + 30 层 SWA）、gated MLA、iHC 4 流超连接、4 层 Engram、
  27 层 ViT + 3D MRoPE、DFly 2.1 MTP、512K+ 位置。
- **SM70 kernel（ABI 20400）**：tiled WMMA prefill attention、split-K decode attention、QPN2 NVFP4 MoE、
  HQ8-32M dense GEMM、IndexPool 压缩打分/选择、Engram gather、视觉、Host-KV FP16/FP8/HQ8、iHC。
- **长上下文**：IndexPool 稀疏 DSA、>65,536 keys 的分段 prefill、Host-RAM prefix/IndexPool 快照、
  TP4 去重的持久化 SSD L3 prefix cache。
- **服务**：OpenAI 兼容 `/v1/chat/completions`（SSE 流式、`reasoning_content` 拆分、Hy4.1 原生工具调用、
  grammar/stop mask、图像输入）、`/v1/models`、`/v1/1cat/status`、`/metrics`；附带 DSH provider 配置。
- **本 fork 的性能优化**：tiled 全头 IndexPool GEMM + 融合打分 epilogue + 按 tile 选择（chunk4096 省
  ~406 MB 显存）；可复用/增量的 decode-frontier prefix 快照；修复 MTP0 长上下文分段 prefill；
  动态 free-VRAM hot-KV 池；512K 生产配置。

## 快速开始

```bash
# 1) 编译 1CatRT + SM70 库（前置依赖见 hy41/docs/USAGE.md）
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 16
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

# 2) 制作 Hy4.1 混合精度包（hy41/quant），再转换为 TP4 的 .1cw
onecat pack --model models/hy41-flash/hybrid --out models/hy41-flash/pack-tp4-full \
  --tp 4 --qpn2 --dense hq8 --include-dfly

# 3) 512K + Host-KV + SSD L3 + MTP7 启动
bash hy41/deploy/run_hy41_service.sh

# 4) 检查
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hybrid","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

默认 512K 配方需要约 **24 GiB 固定 host RAM**（Host-KV）+ **64 GiB SSD**（L3）；每张 V100 显存约
30–31 GiB（权重 + 工作区 + FP16 热 KV）。完整步骤见 [使用说明](hy41/docs/USAGE.md) 与
[Wiki › Usage](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Usage)。

## 文档与 Wiki

| 资源 | 内容 |
|---|---|
| [Wiki Home](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki) | Wiki 导航 |
| [Wiki › Usage](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Usage) | 编译、量化、打包、启动、512K 配方、API、DSH |
| [Wiki › Quantized Model](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quantized-Model) | 专用混合精度模型制作与复现 |
| [Wiki › Precision Modes](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Precision-Modes) | FP16 / FP8 / HQ8 Host-KV 与 L3、容量与取舍 |
| [Wiki › Performance](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Performance) | 完整基准、方法与优化细节 |
| [Wiki › Quality](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Quality) | 参考对齐、验收、KV 保真、MTP7 vs MTP0 与已知边界 |
| [Wiki › Architecture](https://github.com/maniwaroka/1CatRT-hunyuan-flash-41-V100/wiki/Architecture) | 模型映射与 SM70 运行时设计 |
| [hy41/docs/](hy41/docs/) | 仓库内离线文档 |

## 范围、限制与如实说明

- **512K 上下文**已验证容量、启动与短请求；完整 512K token 的 prefill 耗时**尚未**基准测试。
  100K prefill 在打包基准中为 39.77 s（2,514 tok/s）。
- **KV 量化可选**：FP16 为默认且无损；FP8/HQ8 在困难 prompt 上可能翻转 near-tie（已记录 margin）。
  FP8 漂移大于 HQ8。
- **MTP7 vs MTP0** 在低 margin 处出现 near-tie 翻转属预期；16 个探针中除一个正确回答后的续写 token
  外签名全部一致。
- **MTP0** 验收 51/52；一项 100K prefix-extension 的 logprob 偏差 0.096 nats 超过 0.05 严格阈值
  （token 完全一致）。
- **量化探针**仅有小样本 sanity 集；详见 [质量文档](hy41/docs/QUALITY.md)。
- **模型权重不随仓库分发**（160 GB）；请按量化流程制作或从模型发布方获取，模型与权重遵循其自身许可。

## 上游与许可

本仓库是 **[1CatAI/1CatRT](https://github.com/1CatAI/1CatRT) v2.1.0 的 fork**。
上游引擎与本 fork 均采用 **MIT + NO CLAUDE License (MITNC-1.0)**，见 [LICENSE](LICENSE) 与
[NOTICE](NOTICE)；第三方声明见 [hy41/THIRD_PARTY_NOTICES.md](hy41/THIRD_PARTY_NOTICES.md)。
`Hy4.1-flash` 由 Tencent-Hunyuan 开发，本 fork 为独立推理集成，与 Tencent 无隶属或背书关系。
