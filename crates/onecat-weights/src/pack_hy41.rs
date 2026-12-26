// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Pure-Rust Hy4.1-flash hybrid pack (`hy_v4_flash` + `hy41_quant`) to
// TP-sharded `.1cw`: native HQ8-32M dense projections (codes + separate FP16 per-32 scales,
// optional F16 dequant fallback), NVFP4 routed experts (RAW or QPN2 prepacked), rest
// tensors, and host-side Engram metadata (66 GB tables are never copied).

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::format::ONECW_FLAG_HQ8_DENSE;
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_ops::copy_hf_aux_files;

#[path = "pack_hy41_dense.rs"]
pub(crate) mod dense;
#[path = "pack_hy41_hq8.rs"]
pub(crate) mod hq8;
#[path = "pack_hy41_engram.rs"]
pub(crate) mod engram;
#[path = "pack_hy41_experts.rs"]
pub(crate) mod experts;
#[path = "pack_hy41_rest.rs"]
pub(crate) mod rest;
#[path = "pack_hy41_dfly.rs"]
pub(crate) mod dfly;

pub use hq8::Hy41DenseMode;

/// Options for packing the self-contained Hy4.1-flash hybrid pack into `.1cw` shards.
#[derive(Debug, Clone)]
pub struct Hy41PackOptions {
    /// Deduplicate replicated tensors on ranks > 0 (arena still reserves replicated bytes).
    pub dedup_replicated: bool,
    /// Dense projection storage: native HQ8-32M codes/scales (default) or the legacy M1
    /// inverse-WHT-32 FP16 fallback.
    pub dense_mode: Hy41DenseMode,
    /// Include `vit.*` vision tensors when present (default: omitted from the M1 text-only arena).
    pub include_vision: bool,
    /// Include `model.dfly_layers.*` drafter tensors when present (default: omitted).
    pub include_dfly: bool,
    /// Prepack expert NVFP4 weights into 1CatRT QPN2 layout (`nvfp4_qpn2` manifest
    /// layout + header `qpn2_prepacked`); default false keeps the `nvfp4_raw` pack.
    pub prepack_qpn2: bool,
    /// Worker cap (`0` = auto from available parallelism).
    pub workers: usize,
}

impl Default for Hy41PackOptions {
    fn default() -> Self {
        Self {
            dedup_replicated: true,
            dense_mode: Hy41DenseMode::Hq8,
            include_vision: false,
            include_dfly: false,
            prepack_qpn2: false,
            workers: 0,
        }
    }
}

/// Parsed Hy4.1-flash hybrid pack geometry/config.
#[derive(Debug, Clone)]
pub(crate) struct Hy41Spec {
    pub(crate) arch: String,
    pub(crate) num_layers: usize,
    pub(crate) hidden_size: usize,
    pub(crate) vocab_size: usize,
    pub(crate) num_experts: usize,
    pub(crate) moe_intermediate_size: usize,
    pub(crate) routed_hidden_size: usize,
    pub(crate) sparse_layers: Vec<usize>,
    pub(crate) engram_layers_1based: Vec<usize>,
    pub(crate) engram_pad_id: u64,
    pub(crate) engram_seed: u64,
    pub(crate) engram_ngram: usize,
    pub(crate) engram_n_head: usize,
    pub(crate) engram_n_embed: usize,
    pub(crate) engram_primes_raw: serde_json::Map<String, Value>,
    /// Root config vision token ids (Hy4.1: image 120120, video 120124; Engram skips them).
    pub(crate) image_token_id: u64,
    pub(crate) video_token_id: u64,
    pub(crate) dense_file: String,
    pub(crate) experts_file: String,
    pub(crate) engram_file: String,
    pub(crate) rest_file: String,
    pub(crate) dense_manifest_file: String,
    pub(crate) experts_manifest_file: String,
    pub(crate) engram_manifest_file: String,
}

/// True when a parsed `config.json` describes the Hy4.1-flash hybrid pack
/// (`hy_v4_flash` model type / `HYV4Flash...` architecture and/or a root `hy41_quant` block).
pub fn is_hy41_hybrid_value(root: &Value) -> bool {
    let text = root.get("text_config").unwrap_or(root);
    let model_type = text
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("");
    root.get("hy41_quant").is_some()
        || model_type.eq_ignore_ascii_case("hy_v4_flash")
        || arch.to_ascii_lowercase().contains("hyv4flash")
}

/// True when `dir/config.json` is a Hy4.1-flash hybrid pack directory.
pub fn is_hy41_hybrid_dir(dir: &Path) -> bool {
    let cfg = dir.join("config.json");
    fs::read_to_string(&cfg)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .is_some_and(|v| is_hy41_hybrid_value(&v))
}

fn opt_usize(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn req_usize(v: &Value, key: &str) -> Result<usize> {
    opt_usize(v, key).ok_or_else(|| anyhow::anyhow!("config.json missing required integer '{key}'"))
}

fn parse_spec(model_dir: &Path) -> Result<Hy41Spec> {
    let cfg_path = model_dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read '{}'", cfg_path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse '{}'", cfg_path.display()))?;
    if !is_hy41_hybrid_value(&root) {
        bail!(
            "'{}' is not a Hy4.1-flash hybrid config (expected model_type=hy_v4_flash or hy41_quant)",
            cfg_path.display()
        );
    }
    let text = root.get("text_config").unwrap_or(&root);
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("HYV4FlashForConditionalGeneration")
        .to_string();
    let num_layers = req_usize(text, "num_hidden_layers")?;
    let hidden_size = req_usize(text, "hidden_size")?;
    let vocab_size = req_usize(text, "vocab_size")?;
    let num_experts = opt_usize(text, "n_routed_experts")
        .or_else(|| opt_usize(text, "num_experts"))
        .unwrap_or(0);
    let moe_intermediate_size = opt_usize(text, "moe_intermediate_size")
        .or_else(|| opt_usize(text, "routed_expert_hidden_size"))
        .unwrap_or(0);
    let routed_hidden_size =
        opt_usize(text, "routed_expert_hidden_size").unwrap_or(moe_intermediate_size);
    if num_experts == 0 {
        bail!("config.json missing n_routed_experts for Hy4.1-flash");
    }
    if moe_intermediate_size == 0 || routed_hidden_size == 0 {
        bail!("config.json missing moe_intermediate_size/routed_expert_hidden_size");
    }

    let sparse_layers: Vec<usize> = match text.get("mlp_layer_types").and_then(Value::as_array) {
        Some(arr) => arr
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.as_str() == Some("sparse")).then_some(i))
            .collect(),
        None => {
            let first_dense = opt_usize(text, "first_k_dense_replace").unwrap_or(1);
            (first_dense..num_layers).collect()
        }
    };
    if sparse_layers.is_empty() {
        bail!("Hy4.1-flash config resolved no sparse MoE layers");
    }

    let mut engram_layers_1based: Vec<usize> = text
        .get("engram_layer_ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_default();
    engram_layers_1based.sort_unstable();
    let engram_primes_raw = text
        .get("engram_layer_head_vocab_sizes")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    let packs = root
        .get("hy41_quant")
        .and_then(|q| q.get("packs"))
        .cloned()
        .unwrap_or(Value::Null);
    let pack_file = |role: &str, default: &str| -> String {
        packs
            .get(role)
            .and_then(|p| p.get("file"))
            .and_then(Value::as_str)
            .unwrap_or(default)
            .to_string()
    };

    Ok(Hy41Spec {
        arch,
        num_layers,
        hidden_size,
        vocab_size,
        num_experts,
        moe_intermediate_size,
        routed_hidden_size,
        sparse_layers,
        engram_layers_1based,
        engram_pad_id: text
            .get("engram_pad_id")
            .and_then(Value::as_u64)
            .unwrap_or(120002),
        engram_seed: text.get("engram_seed").and_then(Value::as_u64).unwrap_or(0),
        engram_ngram: opt_usize(text, "engram_max_ngram_size").unwrap_or(3),
        engram_n_head: opt_usize(text, "engram_n_head_per_ngram").unwrap_or(8),
        engram_n_embed: opt_usize(text, "engram_n_embed_per_ngram").unwrap_or(768),
        engram_primes_raw,
        image_token_id: root.get("image_token_id").and_then(Value::as_u64).unwrap_or(120_120),
        video_token_id: root.get("video_token_id").and_then(Value::as_u64).unwrap_or(120_124),
        dense_file: pack_file("dense", "dense.hq8"),
        experts_file: pack_file("experts", "experts.nvfp4.bin"),
        engram_file: pack_file("engram", "engram.int8.bin"),
        rest_file: pack_file("rest", "rest.safetensors"),
        dense_manifest_file: "dense_hq8_manifest.json".to_string(),
        experts_manifest_file: "experts_quantized.json".to_string(),
        engram_manifest_file: "engram_quantized.json".to_string(),
    })
}

fn copy_extra_aux_files(model_dir: &Path, out_dir: &Path) -> Result<Vec<String>> {
    let mut copied = copy_hf_aux_files(model_dir, out_dir)?;
    for name in [
        "processor_config.json",
        "configuration.json",
        "LICENSE",
        "chat_template.json",
    ] {
        let src = model_dir.join(name);
        if src.is_file() {
            let dst = out_dir.join(name);
            if src != dst {
                let bytes = fs::read(&src)
                    .with_context(|| format!("failed to read '{}'", src.display()))?;
                fs::write(&dst, &bytes)
                    .with_context(|| format!("failed to write '{}'", dst.display()))?;
            }
            if !copied.iter().any(|c| c == name) {
                copied.push(name.to_string());
            }
        }
    }
    Ok(copied)
}

/// Packs a self-contained Hy4.1-flash hybrid pack directory into TP `rank{r}.1cw` shards.
///
/// M1 text-only layout:
/// - Dense HQ8 entries -> FP16 (row-parallel / column-parallel TP shards or replicated).
/// - `rest.safetensors` non-vision/non-DFly tensors under original HF names
///   (`BF16 -> FP16`, `F32 -> FP32`, `I32 -> INT32`), replicated.
/// - Routed experts converted losslessly from GGML type-40 slots into per-rank
///   `nvfp4_raw` w13/w2 tensors (layers 1..=41).
/// - `hy41_engram_meta.json` points at the read-only 66 GB `engram.int8.bin` (never copied).
pub fn pack_hy41_hybrid_to_onecw(
    model_dir: &Path,
    out_dir: &Path,
    tp_size: usize,
    opts: &Hy41PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("Hy4.1 packer supports tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    if !model_dir.is_dir() {
        bail!(
            "Hy4.1 hybrid model path '{}' must be a directory containing config.json",
            model_dir.display()
        );
    }
    let spec = parse_spec(model_dir)?;
    if spec.hidden_size != 3072
        || spec.vocab_size != 120832
        || spec.num_layers != 42
        || spec.num_experts != 512
        || spec.moe_intermediate_size != 1536
        || spec.routed_hidden_size != 1536
    {
        bail!(
            "unsupported Hy4.1 geometry: layers={} hidden={} vocab={} experts={} moe_inter={} routed_hidden={} \
             (this packer targets Hy4.1-flash 42L/3072/120832/512/1536/1536)",
            spec.num_layers,
            spec.hidden_size,
            spec.vocab_size,
            spec.num_experts,
            spec.moe_intermediate_size,
            spec.routed_hidden_size
        );
    }
    let workers = if opts.workers == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(32)
    } else {
        opts.workers
    };

    let dense_path = model_dir.join(&spec.dense_file);
    let dense_manifest_path = model_dir.join(&spec.dense_manifest_file);
    let experts_path = model_dir.join(&spec.experts_file);
    let experts_manifest_path = model_dir.join(&spec.experts_manifest_file);
    let rest_path = model_dir.join(&spec.rest_file);
    let engram_path = model_dir.join(&spec.engram_file);
    let engram_manifest_path = model_dir.join(&spec.engram_manifest_file);
    for p in [
        &dense_path,
        &dense_manifest_path,
        &experts_path,
        &experts_manifest_path,
        &rest_path,
        &engram_path,
        &engram_manifest_path,
    ] {
        if !p.is_file() {
            bail!(
                "Hy4.1 hybrid pack is missing required file '{}' in '{}'",
                p.display(),
                model_dir.display()
            );
        }
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir '{}'", out_dir.display()))?;

    let prepack_qpn2 = opts.prepack_qpn2;
    let mut writers: Vec<OnecwWriter> = (0..tp)
        .map(|r| {
            OnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                &spec.arch,
                opts.dedup_replicated,
                prepack_qpn2,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    if opts.dense_mode == Hy41DenseMode::Hq8 {
        for w in &mut writers {
            w.add_header_flag(ONECW_FLAG_HQ8_DENSE);
        }
    }

    info!(
        model = %model_dir.display(),
        arch = %spec.arch,
        tp,
        dedup_replicated = opts.dedup_replicated,
        include_vision = opts.include_vision,
        include_dfly = opts.include_dfly,
        dense_mode = opts.dense_mode.as_str(),
        prepack_qpn2,
        "packing Hy4.1-flash hybrid pack to .1cw"
    );

    // Phase 1: replicated tensors (dense replicated subset + rest minus vision/DFly).
    let dense_replicated = dense::emit_dense_replicated(
        &mut writers,
        &dense_path,
        &dense_manifest_path,
        opts.dense_mode,
        workers,
    )?;
    let rest_stats = rest::emit_rest_replicated(
        &mut writers,
        &rest_path,
        opts.include_vision,
        opts.include_dfly,
    )?;
    let (dfly_replicated, dfly_sharded) = if opts.include_dfly {
        let count = dfly::validate_dfly_set(&rest_path)?;
        let replicated = dfly::emit_dfly_replicated(&mut writers, &rest_path)?;
        (replicated, Some(count))
    } else {
        (0usize, None)
    };
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: per-rank sharded dense projections, then routed-expert NVFP4 tensors.
    let dense_sharded = dense::emit_dense_sharded(
        &mut writers,
        &dense_path,
        &dense_manifest_path,
        opts.dense_mode,
        tp,
        workers,
    )?;
    let expert_tensors = experts::emit_experts_sharded(
        &mut writers,
        &experts_path,
        &experts_manifest_path,
        &spec.sparse_layers,
        workers,
        prepack_qpn2,
    )?;
    let dfly_sharded = if let Some(total) = dfly_sharded {
        let sharded = dfly::emit_dfly_sharded(&mut writers, &rest_path, tp)?;
        if dfly_replicated + sharded != total {
            bail!(
                "DFly emission incomplete: {dfly_replicated} replicated + {sharded} sharded != {total}"
            );
        }
        sharded
    } else {
        0usize
    };

    let stats: Vec<OnecwWriteStats> = std::thread::scope(|s| -> Result<Vec<OnecwWriteStats>> {
        let mut handles = Vec::with_capacity(writers.len());
        for w in writers {
            handles.push(s.spawn(move || w.finish()));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("Hy4.1 rank finalize thread panicked"))??,
            );
        }
        Ok(out)
    })?;

    let aux_copied = copy_extra_aux_files(model_dir, out_dir)?;

    // Engram sidecar metadata: points at the read-only 66 GB table, never copied.
    let engram_meta = engram::build_engram_meta(
        model_dir,
        &spec,
        &engram_path,
        &engram_manifest_path,
        &rest_path,
    )?;
    fs::write(
        out_dir.join("hy41_engram_meta.json"),
        serde_json::to_vec_pretty(&engram_meta)?,
    )
    .context("failed to write hy41_engram_meta.json")?;

    let total_disk_bytes: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();

    let pack_format = match opts.dense_mode {
        Hy41DenseMode::Hq8 => "hy41_m2_hq8_v1",
        Hy41DenseMode::F16 => "hy41_m1_text_only_v1",
    };
    let dense_layout = match opts.dense_mode {
        Hy41DenseMode::Hq8 => "hq8_wht32",
        Hy41DenseMode::F16 => "fp16_row_major",
    };
    let meta_json = json!({
        "source_model": model_dir.display().to_string(),
        "source_format": "hy41_hybrid",
        "pack_format": pack_format,
        "dense_mode": opts.dense_mode.as_str(),
        "dense_layout": dense_layout,
        "model_arch": spec.arch,
        "tp_size": tp,
        "pp_size": 1,
        "dedup_replicated": opts.dedup_replicated && tp > 1,
        "include_vision": opts.include_vision,
        "has_vision": opts.include_vision,
        "include_dfly": opts.include_dfly,
        "prepack_qpn2": prepack_qpn2,
        "qpn2_prepacked": prepack_qpn2,
        "expert_layout": experts::expert_layout(prepack_qpn2),
        "dense_entries": dense_replicated + dense_sharded,
        "dense_replicated": dense_replicated,
        "dense_sharded": dense_sharded,
        "rest_emitted": rest_stats.emitted,
        "omitted_vision": rest_stats.omitted_vision,
        "omitted_dfly": rest_stats.omitted_dfly,
        "dfly_replicated": dfly_replicated,
        "dfly_sharded": dfly_sharded,
        "has_dfly": opts.include_dfly,
        "expert_layers": spec.sparse_layers.len(),
        "experts_per_layer": spec.num_experts,
        "expert_tensors_per_rank": expert_tensors,
        "engram_meta_file": "hy41_engram_meta.json",
        "aux_files": aux_copied,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        "has_mtp": false,
        "has_dflash2": false,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta_json)?,
    )
    .context("failed to write pack_meta.json")?;

    info!(
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        "Hy4.1-flash .1cw pack complete"
    );

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: spec.arch,
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: false,
        has_dflash2: false,
    })
}

#[cfg(test)]
#[path = "pack_hy41_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pack_hy41_experts_tests.rs"]
mod experts_tests;

#[cfg(test)]
#[path = "pack_hy41_real_tests.rs"]
mod real_tests;
