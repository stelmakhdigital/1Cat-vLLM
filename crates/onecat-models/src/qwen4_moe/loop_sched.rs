// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Qwen4-MoE recurrent-depth ("looped") layer-visit schedule.
//
// Loads an `alesha-v3` adapter's `loop_config` (from `ckpt_final.json`, shipped next to
// `ckpt_final.safetensors`, never merged into the base weights) and derives the layer-visit
// schedule executed by `forward_target_layers_range_with_ptrs`:
//   prelude `[0..core_start)` x 1  ->  core `[core_start..core_end)` x `num_passes`  ->  coda `[core_end..num_layers)` x 1.
// `num_passes == 1` reproduces the stock layer order exactly (identity gate).
// Cross-pass adapter math (gated workspace entry, per-pass LoRA/mixers, stop-guard) is applied
// on top of this schedule in a later stage; this module is pure planning + validation.
//
// Reference semantics: `jasontitus/loopedqwen-next` (`loop_math.py`), same `alesha-v3` format.

use anyhow::{Result, bail};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Qwen4LoopConfig {
    /// First recurrent layer (inclusive).
    pub(super) core_start: usize,
    /// First layer after the recurrent core (exclusive).
    pub(super) core_end: usize,
    /// Runtime depth `T` applied to the core.
    pub(super) num_passes: usize,
}

impl Qwen4LoopConfig {
    /// Parse the `loop_config` object out of an `alesha-v3` `ckpt_final.json` document.
    pub(super) fn from_json(raw: &str) -> Result<Self> {
        let doc: Value = serde_json::from_str(raw)?;
        let lc = doc.get("loop_config").unwrap_or(&doc);
        let get = |k: &str| lc.get(k).and_then(Value::as_u64);
        let (Some(core_start), Some(core_end), Some(num_passes)) =
            (get("core_start"), get("core_end"), get("num_passes"))
        else {
            bail!("loop_config missing core_start/core_end/num_passes");
        };
        let cfg = Self {
            core_start: core_start as usize,
            core_end: core_end as usize,
            num_passes: num_passes.max(1) as usize,
        };
        cfg.validate(usize::MAX)?;
        Ok(cfg)
    }

    pub(super) fn validate(&self, num_layers: usize) -> Result<()> {
        if self.core_start >= self.core_end || self.core_end > num_layers || self.num_passes == 0
        {
            bail!(
                "invalid loop_config core=[{}..{}) passes={num_passes} for {num_layers} layers",
                self.core_start,
                self.core_end,
                num_passes = self.num_passes
            );
        }
        Ok(())
    }

    /// Full `[(layer_idx, pass_idx)]` visit schedule over a `num_layers`-layer stack.
    pub(super) fn visits(&self, num_layers: usize) -> Vec<(usize, usize)> {
        let mut visits =
            Vec::with_capacity(self.core_start + self.core_span() * self.num_passes + num_layers);
        for i in 0..self.core_start {
            visits.push((i, 0));
        }
        for pass in 0..self.num_passes {
            for i in self.core_start..self.core_end {
                visits.push((i, pass));
            }
        }
        for i in self.core_end..num_layers {
            visits.push((i, 0));
        }
        visits
    }

    fn core_span(&self) -> usize {
        self.core_end - self.core_start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
        "version": 3, "arch": "qwen4_exp",
        "loop_config": { "core_start": 16, "core_end": 32, "num_passes": 2, "mode": "gated_workspace" }
    }"#;

    #[test]
    fn parses_alesha_v3_loop_config() {
        let cfg = Qwen4LoopConfig::from_json(SAMPLE).unwrap();
        assert_eq!(
            cfg,
            Qwen4LoopConfig {
                core_start: 16,
                core_end: 32,
                num_passes: 2
            }
        );
    }

    #[test]
    fn rejects_missing_fields_and_empty_core() {
        assert!(Qwen4LoopConfig::from_json(r#"{"loop_config":{"core_start":1}}"#).is_err());
        assert!(
            Qwen4LoopConfig::from_json(
                r#"{"loop_config":{"core_start":8,"core_end":8,"num_passes":2}}"#
            )
            .is_err()
        );
    }

    #[test]
    fn t1_identity_covers_stock_order_exactly_once() {
        let cfg = Qwen4LoopConfig {
            core_start: 16,
            core_end: 32,
            num_passes: 1,
        };
        let visits = cfg.visits(48);
        assert_eq!(visits.len(), 48);
        let layers: Vec<usize> = visits.iter().map(|(l, _)| *l).collect();
        assert_eq!(layers, (0..48).collect::<Vec<_>>());
        assert!(visits.iter().all(|&(_, p)| p == 0));
    }

    #[test]
    fn t2_recurses_core_and_keeps_prelude_coda_single() {
        let cfg = Qwen4LoopConfig {
            core_start: 16,
            core_end: 32,
            num_passes: 2,
        };
        let visits = cfg.visits(48);
        assert_eq!(visits.len(), 16 + 16 * 2 + 16);
        // prelude once
        assert_eq!(&visits[..16], &(0..16).map(|l| (l, 0)).collect::<Vec<_>>()[..]);
        // core: all 16 layers on pass 0 then pass 1
        for pass in 0..2 {
            for off in 0..16 {
                assert_eq!(visits[16 + (pass * 16) + off], (16 + off, pass));
            }
        }
        // coda once
        assert_eq!(
            &visits[48..],
            &(32..48).map(|l| (l, 0)).collect::<Vec<_>>()[..]
        );
    }

    #[test]
    fn validate_rejects_core_beyond_stack() {
        let cfg = Qwen4LoopConfig {
            core_start: 16,
            core_end: 64,
            num_passes: 2,
        };
        assert!(cfg.validate(48).is_err());
        assert!(cfg.validate(64).is_ok());
    }
}
