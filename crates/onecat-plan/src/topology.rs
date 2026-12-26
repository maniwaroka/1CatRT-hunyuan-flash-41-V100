// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep Attention-DP x Global-EP & L3 NVMe Topology Configuration.

use std::path::PathBuf;

use anyhow::{Result, bail};
use onecat_ops::DeviceInfo;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Fixed-capacity Copy directory path for `--l3-nvme-dir` (max 255 UTF-8 bytes). Keeps
/// `TopologyConfig` / `SchedulerPolicyConfig` `Copy` and `EngineConfig` within its 25-field cap.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct L3DirPath {
    buf: [u8; 256],
    len: u16,
}

impl Default for L3DirPath {
    fn default() -> Self {
        Self {
            buf: [0u8; 256],
            len: 0,
        }
    }
}

impl L3DirPath {
    pub fn new(path: &str) -> Result<Self> {
        let b = path.as_bytes();
        if b.len() > 255 {
            bail!(
                "--l3-nvme-dir path too long ({} bytes; max 255): {}",
                b.len(),
                path
            );
        }
        let mut buf = [0u8; 256];
        buf[..b.len()].copy_from_slice(b);
        Ok(Self {
            buf,
            len: b.len() as u16,
        })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }

    #[inline]
    pub fn as_path(&self) -> PathBuf {
        PathBuf::from(self.as_str())
    }
}

impl std::fmt::Debug for L3DirPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl std::fmt::Display for L3DirPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for L3DirPath {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for L3DirPath {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        L3DirPath::new(&s).map_err(serde::de::Error::custom)
    }
}

/// Strongly-typed Copy-friendly topology & storage tier policy nested inside
/// [`crate::SchedulerPolicyConfig`] so [`crate::EngineConfig`] stays strictly within `<= 25` fields.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopologyConfig {
    /// Number of Attention Data-Parallel replica groups coordinated in lockstep (`1` = standard TP).
    #[serde(default = "default_one")]
    pub dp_size: usize,
    /// Number of Expert-Parallel shards spanning all ranks in lockstep (`1` = no EP).
    #[serde(default = "default_one")]
    pub ep_size: usize,
    /// Allow fast intra-node cross-DP KV prefix migration (NVLink / RoCE) on load imbalance.
    #[serde(default = "default_true")]
    pub dp_kv_migrate: bool,
    /// Minimum matched prefix tokens required before migrating KV across DP groups.
    #[serde(default = "default_migrate_min_tokens")]
    pub dp_kv_migrate_min_tokens: usize,
    /// L3 NVMe KV cache capacity in GiB (`0.0` disables L3 tiering).
    #[serde(default)]
    pub l3_nvme_gb: f32,
    /// Directory for the persistent SSD L3 prefix cache (required when `l3_nvme_gb > 0` on the
    /// single-node engine; DP coordinator keeps the metadata-only tier when empty).
    #[serde(default)]
    pub l3_nvme_dir: L3DirPath,
    /// Enforce pure Prefill / Decode phase separation (disables mixed chunked-prefill steps).
    #[serde(default)]
    pub phase_separated_only: bool,
}

fn default_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}

fn default_migrate_min_tokens() -> usize {
    4096
}

impl Default for TopologyConfig {
    fn default() -> Self {
        Self {
            dp_size: 1,
            ep_size: 1,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: default_migrate_min_tokens(),
            l3_nvme_gb: 0.0,
            l3_nvme_dir: L3DirPath::default(),
            phase_separated_only: false,
        }
    }
}

impl TopologyConfig {
    /// Returns `true` when multi-group lockstep DPxEP coordination is enabled (`dp_size > 1`).
    #[inline]
    pub const fn is_lockstep_dp(&self) -> bool {
        self.dp_size > 1
    }

    pub fn validate(&self, tp_size: usize) -> Result<()> {
        if self.dp_size == 0 || self.dp_size > 16 {
            bail!("dp_size must be in 1..=16 (got {})", self.dp_size);
        }
        if self.ep_size == 0 || self.ep_size > 64 {
            bail!("ep_size must be in 1..=64 (got {})", self.ep_size);
        }
        let world = self.dp_size.saturating_mul(tp_size.max(1));
        if self.ep_size > 1 && self.ep_size > world {
            bail!(
                "ep_size ({}) cannot exceed dp_size * tp_size ({} * {} = {})",
                self.ep_size,
                self.dp_size,
                tp_size,
                world
            );
        }
        if !self.l3_nvme_gb.is_finite() || self.l3_nvme_gb < 0.0 {
            bail!(
                "l3_nvme_gb must be finite and non-negative (got {})",
                self.l3_nvme_gb
            );
        }
        Ok(())
    }
}

/// Returns `true` when `selected_hw` forms either a full-mesh NVLink clique or an 8-GPU
/// 2x4 Dual-Island NVLink bridge (`0..4` and `4..8` full-mesh + direct `i <-> i ^ 4` bridges).
pub(crate) fn has_nvlink_p2p_topology(selected_hw: &[&DeviceInfo], selected_ids: &[i32]) -> bool {
    let has_link = |info: &DeviceInfo, peer_id: i32| -> bool {
        peer_id == info.device_id
            || (info.nvlink_peers_mask & 1u32.checked_shl(peer_id as u32).unwrap_or(0)) != 0
    };
    if selected_hw.len() < selected_ids.len() {
        return false;
    }
    if selected_hw
        .iter()
        .all(|info| selected_ids.iter().all(|&p| has_link(info, p)))
    {
        return true;
    }
    selected_ids.len() == 8
        && selected_hw.iter().enumerate().all(|(i, info)| {
            let island = i & !3;
            (0..4).all(|j| has_link(info, selected_ids[island + j]))
                && has_link(info, selected_ids[i ^ 4])
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_defaults_and_validation() {
        let def = TopologyConfig::default();
        assert!(!def.is_lockstep_dp());
        assert!(def.validate(4).is_ok());

        let dp2_ep8 = TopologyConfig {
            dp_size: 2,
            ep_size: 8,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: 4096,
            l3_nvme_gb: 256.0,
            l3_nvme_dir: L3DirPath::new("/tmp/l3-cache").unwrap(),
            phase_separated_only: true,
        };
        assert!(dp2_ep8.is_lockstep_dp());
        assert!(dp2_ep8.validate(4).is_ok());
        assert!(dp2_ep8.validate(2).is_err());

        let bad_nvme = TopologyConfig {
            l3_nvme_gb: -1.0,
            ..Default::default()
        };
        assert!(bad_nvme.validate(4).is_err());

        // Fixed-capacity path roundtrips through JSON and rejects >255-byte paths.
        let dir = L3DirPath::new("/var/cache/hy41/l3").unwrap();
        assert_eq!(dir.as_str(), "/var/cache/hy41/l3");
        assert!(!dir.is_empty());
        assert!(L3DirPath::new(&"x".repeat(256)).is_err());
        let with_dir = TopologyConfig {
            l3_nvme_gb: 64.0,
            l3_nvme_dir: dir,
            ..Default::default()
        };
        let json = serde_json::to_string(&with_dir).unwrap();
        let back: TopologyConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.l3_nvme_dir.as_str(), "/var/cache/hy41/l3");
        assert_eq!(back.l3_nvme_gb, 64.0);
    }
}
