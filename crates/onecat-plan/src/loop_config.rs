// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Looped-transformer (Mistral 5) configuration (L1).
//
// Threaded into `SM70ExecutionPlan` resolution separately from `EngineConfig`,
// following the `CvecConfig` / `RefusalConfig` precedent. The sidecar under
// `dir` is not read in P1 (loading is P2); only the pass count affects the plan.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Looping knobs for Mistral 5: `prelude x1, core xT, coda x1` visits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopConfig {
    /// Optional loop-sidecar directory (accepted in P1, ignored with a warn).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    /// Number of core passes (`T`). Values below 1 clamp to 1 via [`Self::passes`].
    #[serde(default = "default_loop_passes")]
    pub passes: usize,
}

fn default_loop_passes() -> usize {
    1
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            dir: None,
            passes: 1,
        }
    }
}

impl LoopConfig {
    /// Whether looping is actually requested: more than one core pass, or a sidecar dir.
    pub fn is_active(&self) -> bool {
        self.passes() > 1 || self.dir.is_some()
    }

    /// Effective core-pass count: `0` (and any value below 1) clamps to 1.
    pub fn passes(&self) -> usize {
        self.passes.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_contract() {
        let cfg = LoopConfig::default();
        assert_eq!(cfg.dir, None);
        assert_eq!(cfg.passes, 1);
        assert_eq!(cfg.passes(), 1);
        assert!(!cfg.is_active());
    }

    #[test]
    fn is_active_requires_passes_above_one_or_dir() {
        assert!(!LoopConfig {
            dir: None,
            passes: 1,
        }
        .is_active());
        assert!(LoopConfig {
            dir: None,
            passes: 2,
        }
        .is_active());
        assert!(LoopConfig {
            dir: Some(PathBuf::from("loop-sidecar")),
            passes: 1,
        }
        .is_active());
    }

    #[test]
    fn passes_clamps_zero_to_one() {
        assert_eq!(
            LoopConfig {
                dir: None,
                passes: 0,
            }
            .passes(),
            1
        );
        assert_eq!(
            LoopConfig {
                dir: None,
                passes: 3,
            }
            .passes(),
            3
        );
        // Clamped zero is not active on its own.
        assert!(!LoopConfig {
            dir: None,
            passes: 0,
        }
        .is_active());
    }
}
