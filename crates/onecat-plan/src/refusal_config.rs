// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Refusal-projection configuration (Mistral 5, R2).
//
// Threaded into `SM70ExecutionPlan` resolution separately from `EngineConfig`,
// following the `CvecConfig` precedent.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Refusal-direction projection knobs (single FP32 direction per layer in a
/// `cvec-v1` `adapter.json` + `.safetensors` pair; tensors are `refusal.<layer>`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefusalConfig {
    /// Path to the `.safetensors` refusal file (`adapter.json` sits next to it).
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// Absolute projection strength (0.0 = disabled; direction stored raw in the file).
    #[serde(default)]
    pub scale: f32,
}

impl Default for RefusalConfig {
    fn default() -> Self {
        Self {
            path: None,
            scale: 0.0,
        }
    }
}

impl RefusalConfig {
    /// Whether the projection is actually requested: a file plus a non-zero scale.
    pub fn is_active(&self) -> bool {
        self.path.is_some() && self.scale != 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_contract() {
        let cfg = RefusalConfig::default();
        assert_eq!(cfg.path, None);
        assert_eq!(cfg.scale, 0.0);
        assert!(!cfg.is_active());
    }

    #[test]
    fn is_active_requires_path_and_nonzero_scale() {
        assert!(!RefusalConfig {
            path: Some(PathBuf::from("refusal.safetensors")),
            scale: 0.0,
        }
        .is_active());
        assert!(!RefusalConfig {
            path: None,
            scale: 1.0,
        }
        .is_active());
        assert!(RefusalConfig {
            path: Some(PathBuf::from("refusal.safetensors")),
            scale: 1.0,
        }
        .is_active());
        assert!(RefusalConfig {
            path: Some(PathBuf::from("refusal.safetensors")),
            scale: -0.5,
        }
        .is_active());
    }
}
