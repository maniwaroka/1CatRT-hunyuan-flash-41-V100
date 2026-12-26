// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Hy4.1-flash 3D MRoPE staging + persistent history for IndexPool.
//
// Prefill chunks of a vision prompt carry per-token `[t, h, w]` coordinates from the engine
// (`StepInput.mrope_positions`, built from the span grid `[1, rows, cols+1]`). Decode steps
// of the same prompt are isotropic: 1CatRT schedules Hy41 as `uses_physical_kv_positions=false`,
// so `StepInput.positions = logical index + mrope_position_delta` (all three axes equal).
//
// Two consumers need the 3D coordinates:
//   * attention / indexer query rope: only the current step's coordinates (mrope table staged
//     for the step when `mrope_positions` is present; decode reuses the scalar tail-64 rope
//     with the already-offset `positions`);
//   * IndexPool pooled keys: each 4-token group is roped at the MRoPE position of its first
//     token `4*g`, which may lie in an earlier chunk or in the prompt during decode. A
//     persistent host/device table tracks coordinates for logical positions `0..prompt_len`;
//     positions past the table use the isotropic decode delta (`idx + delta`).

use anyhow::{Result, bail};
use onecat_ops::{OnecatStream, Session};

use crate::StepInput;

use super::Hy41FlashRank;

impl Hy41FlashRank {
    /// Stages the current step's MRoPE tables and updates the persistent pool-key history.
    /// Returns `(rope_stride, pool_delta)`: `rope_stride > 0` selects the 3D MRoPE rope kernel
    /// for q/k_pe/indexer queries with `d_mrope_rope_positions` laid out `[3, rope_stride]`;
    /// `pool_delta` is the isotropic delta for decode-time pooled keys past the history.
    pub(super) fn prepare_mrope(
        &mut self,
        sess: &Session,
        input: &StepInput,
        logical: &[i32],
        stream: OnecatStream,
    ) -> Result<(usize, i32)> {
        let num_tokens = input.num_tokens.max(0) as usize;
        if num_tokens == 0 {
            return Ok((0, 0));
        }
        if logical.len() != num_tokens {
            bail!("Hy4.1 MRoPE: logical positions len {} != num_tokens {num_tokens}", logical.len());
        }
        // A fresh prompt starting at logical position 0 resets the persistent history.
        let reset = logical.first() == Some(&0) && input.positions.first() == Some(&0);
        if reset || input.positions.first() == Some(&0) {
            self.mrope_hist.clear();
            self.mrope_pool_active = false;
            self.mrope_pool_tab_len = 0;
        }

        let mut rope_stride = 0usize;
        let mut pool_delta = 0i32;
        let pos3d = input
            .mrope_positions
            .as_deref()
            .filter(|p| !p.is_empty());
        if let Some(pos3d) = pos3d {
            if pos3d.len() != num_tokens {
                bail!(
                    "Hy4.1 MRoPE: mrope_positions len {} != num_tokens {num_tokens}",
                    pos3d.len()
                );
            }
            // Stage the step's [3, T] table (T plane, H plane, W plane) for the rope kernel.
            let mut flat = vec![0i32; 3 * num_tokens];
            for (t, &[a, b, c]) in pos3d.iter().enumerate() {
                flat[t] = a;
                flat[num_tokens + t] = b;
                flat[2 * num_tokens + t] = c;
            }
            self.bufs
                .d_mrope_rope_positions
                .copy_from_host_slice(&flat, stream)?;
            rope_stride = num_tokens;

            // Extend the persistent logical-index history (prompt tokens only).
            let max_pos = logical.iter().copied().max().unwrap_or(-1);
            if max_pos >= 0 {
                let need = max_pos as usize + 1;
                if need > self.mrope_max_positions {
                    bail!(
                        "Hy4.1 MRoPE: position {max_pos} exceeds --max-context capacity {}",
                        self.mrope_max_positions
                    );
                }
                if self.mrope_hist.len() < need {
                    self.mrope_hist.resize(need, [0, 0, 0]);
                }
                for (t, &pos) in logical.iter().enumerate() {
                    if pos < 0 {
                        bail!("Hy4.1 MRoPE: negative logical position {pos}");
                    }
                    self.mrope_hist[pos as usize] = pos3d[t];
                }
                self.mrope_pool_active = true;
                let tab_len = self.mrope_hist.len();
                if tab_len > 0 {
                    if self.mrope_pool_table.is_none() {
                        self.mrope_pool_table = Some(sess.alloc_zeroed(
                            3 * self.mrope_max_positions * 4,
                            stream,
                        )?);
                    }
                    let mut pflat = vec![0i32; 3 * tab_len];
                    for i in 0..tab_len {
                        pflat[i] = self.mrope_hist[i][0];
                        pflat[tab_len + i] = self.mrope_hist[i][1];
                        pflat[2 * tab_len + i] = self.mrope_hist[i][2];
                    }
                    self.mrope_pool_table
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("mrope pool table missing"))?
                        .copy_from_host_slice(&pflat, stream)?;
                    self.mrope_pool_tab_len = tab_len;
                }
            }
        } else if self.mrope_pool_active {
            // Decode after a VLM prompt: isotropic positions include `mrope_position_delta`.
            // `positions - logical` recovers the delta for pooled-key positions past the
            // prompt history (and equals 0 on plain text prefills).
            for (s, &q_start) in input.query_start_loc.iter().take(input.num_seqs.max(0) as usize).enumerate() {
                let q0 = q_start as usize;
                if q0 < num_tokens && q0 < input.positions.len() && q0 < logical.len() {
                    let d = input.positions[q0] - logical[q0];
                    if s == 0 {
                        pool_delta = d;
                    }
                }
            }
        }
        Ok((rope_stride, pool_delta))
    }
}
