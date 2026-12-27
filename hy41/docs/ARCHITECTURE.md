# Architecture — Hy4.1-flash in 1CatRT (SM70)

## 1. Model overview

Hy4.1-flash is a hybrid-attention MoE model with a custom compressed attention index:

- **42 text layers**:
  - **12 DSA layers** (`deepseek_sparse_attention`) at `0,1,5,9,13,17,21,25,29,33,37,41`
  - **30 SWA layers** (`sliding_attention`, window 512)
- **DSA**: MLA with `qk_nope=192`, `qk_rope=64` (qk total 256), `v=256`, `q_lora=1024`,
  `kv_lora=512`, RoPE θ=1e7; **IndexPool** compressed attention: 16 heads × 128,
  group=4, top-k 2048 / group top-k 512, gated 4-token pooling with causal selection.
- **SWA**: 64 heads, `v=256`, RoPE θ=1e4.
- **Shared machinery**: gated MLA (`linear_gate` sigmoid elementwise gate), learnable
  attention sink, post-projection RMSNorm, q/kv latent norms.
- **iHC** (4-stream hyper-connections): per sublayer `hc_pre.hc_fn [8,12288]`, `hc_base [8]`,
  `hc_scale [2]`; sigmoid-based pre/post mixing across 4 residual streams.
- **MoE**: layer 0 dense MLP (intermediate 13,824), layers 1..41 LatentMoE with
  512 routed experts (top-16) + 1 shared expert; router sigmoid + bias correction;
  routed clamp 10.0; routed scaling 3.998; combine output norm.
- **Engram**: 4 layers (0-based 1, 11, 21, 31), 3-gram hashing (bigram + trigram, 8 heads
  each → 16 columns), row dim 96, 4 tables totaling 660M rows; 5 dense projections per
  layer; injection before attention when a token has any valid head; token-local history
  handling implemented to match the reference.
- **Vision**: 27-layer ViT, hidden 1152, 16 heads, patch 16, MLP 4304, LayerNorm, plus
  3D MRoPE position handling for image placeholders; image tokens integrated into the text
  sequence through the model's `vit.perceive` path.
- **DFly 2.1**: 5-layer MLA drafter with `mtp_fusion`, logit correction, confidence head,
  M-RoPE/image support; used as MTP with up to 7 draft steps (`--mtp-steps 7`).

## 2. Runtime components (fork additions highlighted)

| Layer | Implementation |
|---|---|
| Model runner | `crates/onecat-models/src/hy41_flash/{mod,forward,attention,indexer,moe,engram,vision,dfly,prefix_state,tiered_kv,l3_state,runner,types,weights*}.rs` |
| Planning | `crates/onecat-plan/src/{hy41_config,hy41_scratch,host_kv_fp8}.rs` — context/VRAM budget, prefill-chunk caps, Host-KV capacities, codec validation |
| Packer | `crates/onecat-weights/src/pack_hy41*.rs` — hybrid pack → `.1cw` TP4 ranks (HQ8 dense, QPN2 experts, vision, DFly, Engram) |
| SM70 kernels | `csrc/sm70/kernels/hy41/` (IndexPool, MLA/attention, iHC, Engram, vision, Host-KV FP16/FP8/HQ8), `csrc/core/include/onecat/ops_hy41*.h` |
| Serving | `crates/onecat-serve/` — OpenAI chat/completions, reasoning split, native Hy4.1 tool parser, grammars, streaming, metrics/status |
| Persistence | `crates/onecat-kv/src/l3_*` + `crates/onecat-engine/src/engine/l3_prefix.rs` — SSD L3 prefix cache |
| CLI | `onecat pack`, `onecat plan`, `onecat serve`, `onecat bench`, `onecat doctor`, `onecat audit-ptx` |

## 3. Attention and long-context path

1. **Prefill/chunk (`seq_len > 2048`, `q_len > 1`)**: indexer updates pooled keys for
   completed 4-token groups, computes per-head scores for all causal pools and selects top
   pools per position; attention gathers selected keys (`mask_mode=2` over absolute selected
   positions). The fork **tiles the indexer query dimension**: one all-head GEMM per tile +
   fused score epilogue + per-tile selection. This avoids materializing the full
   `[T,max_pools]` score matrix and supports chunk 8192 / large context.
2. **Decode (`q_len = 1`)**: compact sparse gather of selected rows, expansion to selected
   length, mask-mode attention. MTP7 verify uses a **unique union** of per-row selections
   for up to 8 rows, with the exact per-row mask retained over the union.
3. **Segmented prefill** (`key_count > 65,536`): streams key segments through gather/expand
   and mask2 attention; FP32 online-softmax accum/finalize combines segment outputs. This
   bounds attention scratch at ~0.62 GiB instead of growing with context.
4. **Prefix snapshots**: full per-DSA-layer IndexPool state is saved in host RAM slots.
   Decode-frontier saves are incremental when a slot already holds a validated tail-free
   snapshot (trailing 4 pooled rows per layer compared against device state).
5. **SSD L3**: hash-addressed prefix entries (KV + IndexPool state) with xxh64 validation,
   LRU eviction, atomic tmp/rename; TP4 dedup writes one shared KV+state file per entry
   (identical across ranks). FP16/FP8/HQ8 page formats are fingerprinted separately.
   A true multi-tail shared-prefix boundary (e.g. reused system/tool prompt) is detected at
   admission from the RadixTree (root-most boundary, promoted after repeated observations),
   persisted in a single protected L3 slot recorded in `l3-cache/shared_prefix.bin` (survives
   restart), and automatically replaces/evicts the old protected entry when the shared prefix
   changes. Active L3 restore entries are disk-pinned until their restore step commits/aborts
   so same-step save reservations cannot evict them. Admission prefers a deeper L3 candidate
   over a shallower L2 state boundary, and warm large prompts with short uncached tails skip
   ordinary Endpoint L3 exports on the first-token critical path (shared candidates persist).

## 4. Host-KV and precision

- GPU hot pool is FP16 (`[hot blocks][16][576]` per layer) for all modes.
- Authoritative Host-KV slab (24 GiB default) stores FP16, FP8 E4M3, or HQ8-like A pages;
  TP4 ranks share one slab. Scatter/seed writes `dequant(quant(row))` into hot rows for
  FP8/HQ8 so hot hits and host hits match bitwise.
- FP16 default; FP8/HQ8 need `--hicache-gb > 0`; FP8/HQ8 capacities and accuracy tables are
  in [PRECISION.md](PRECISION.md).

## 5. OpenAI interface normalization

- Parser family `hy41` auto-detected from model family/name `hy41_flash` / `hy4.1`.
- Official Hy4.1 chat template rendered natively (Python `str.format` + `tojson` compat);
  `reasoning_effort` normalized to `high` / `no_think`.
- `<think:opensource>…</think:opensource>` split into `reasoning_content` vs `content` for
  non-streaming and streaming responses.
- Native tool tags (`<tool_calls:opensource>`, `<tool_call:opensource>`,
  `<arg_key:opensource>`, `<arg_value:opensource>`) parsed/streamed into OpenAI
  `tool_calls`, with a grammar/stop-mask path for strict tool choice.
- Vision accepts OpenAI-style data-URL images; tokenization/placeholder expansion matches
  the model's image processor.

## 6. Numerical policy

- All kernel math for Hy4.1 is FP32/FP16 on SM70 (no FP8/FP4 tensor cores on V100); quantized
  weights are dequantized on the fly inside kernels. No hidden re-quantization of the hybrid
  pack is performed at pack time.
- Reference parity checks and documented near-ties are reported in [QUALITY.md](QUALITY.md).
