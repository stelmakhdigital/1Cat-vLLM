// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Activation-steering (cvec) configuration.
//
// Kept separate from `EngineConfig` (strict <= 25-field ceiling), following the
// `SchedulerPolicyConfig` precedent: it is threaded into `SM70ExecutionPlan`
// resolution separately and never stored in `EngineConfig`.

use std::path::PathBuf;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Activation-steering (cvec) knobs for refusal control (Mistral 5, P1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CvecConfig {
    /// Path to the `.safetensors` steering file (`adapter.json` sits next to it).
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// `add` steering strength (applied only inside reasoning, past `start`).
    #[serde(default)]
    pub add_scale: f32,
    /// `project` (orthogonalization) strength (applied at every steered layer).
    #[serde(default)]
    pub project_scale: f32,
    /// First steered layer (inclusive).
    #[serde(default)]
    pub layers_first: usize,
    /// Last steered layer (inclusive); `None` means the last model block.
    #[serde(default)]
    pub layers_last: Option<usize>,
    /// Minimum reasoning-token offset (`t_think`) before `add` steering activates.
    #[serde(default = "default_cvec_start")]
    pub start: usize,
}

fn default_cvec_start() -> usize {
    512
}

impl Default for CvecConfig {
    fn default() -> Self {
        Self {
            path: None,
            add_scale: 0.0,
            project_scale: 0.0,
            layers_first: 0,
            layers_last: None,
            start: default_cvec_start(),
        }
    }
}

impl CvecConfig {
    /// Whether steering is actually requested: a file plus a non-zero scale.
    pub fn is_active(&self) -> bool {
        self.path.is_some() && (self.add_scale != 0.0 || self.project_scale != 0.0)
    }
}

/// Parses a `--cvec-layers` spec of the form `FIRST:LAST` into
/// `(first, Some(last))`. A bare `FIRST` (or a trailing `FIRST:`) yields
/// `(first, None)`, i.e. steered through the last model block.
pub fn parse_layers(spec: &str) -> Result<(usize, Option<usize>)> {
    let mut parts = spec.split(':');
    let first_raw = parts.next().unwrap_or("");
    if first_raw.is_empty() {
        bail!("invalid --cvec-layers '{spec}' (expected FIRST:LAST)");
    }
    let first: usize = first_raw.trim().parse().map_err(|_| {
        anyhow::anyhow!("invalid --cvec-layers '{spec}' (expected FIRST:LAST)")
    })?;
    let Some(last_raw) = parts.next() else {
        return Ok((first, None));
    };
    if parts.next().is_some() {
        bail!("invalid --cvec-layers '{spec}' (expected FIRST:LAST)");
    }
    if last_raw.trim().is_empty() {
        return Ok((first, None));
    }
    let last: usize = last_raw.trim().parse().map_err(|_| {
        anyhow::anyhow!("invalid --cvec-layers '{spec}' (expected FIRST:LAST)")
    })?;
    if last < first {
        bail!("invalid --cvec-layers '{spec}' (last {last} < first {first})");
    }
    Ok((first, Some(last)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_contract() {
        let cfg = CvecConfig::default();
        assert_eq!(cfg.path, None);
        assert_eq!(cfg.add_scale, 0.0);
        assert_eq!(cfg.project_scale, 0.0);
        assert_eq!(cfg.layers_first, 0);
        assert_eq!(cfg.layers_last, None);
        assert_eq!(cfg.start, 512);
        assert!(!cfg.is_active());
    }

    #[test]
    fn parse_layers_accepts_range_and_open_ended() {
        assert_eq!(parse_layers("0:31").unwrap(), (0, Some(31)));
        assert_eq!(parse_layers("4").unwrap(), (4, None));
        assert_eq!(parse_layers("4:").unwrap(), (4, None));
        assert!(parse_layers("31:0").is_err());
        assert!(parse_layers("x:1").is_err());
        assert!(parse_layers("0:1:2").is_err());
        assert!(parse_layers(":5").is_err());
        assert!(parse_layers("").is_err());
    }
}
