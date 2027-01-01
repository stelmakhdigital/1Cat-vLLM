// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 cvec (activation steering) gate + device runtime.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::SM70ExecutionPlan;
use onecat_weights::cvec::CvecFile;
use tracing::warn;

/// `[THINK]` token id.
pub(super) const THINK_OPEN_TOKEN: i32 = 34;
/// `[/THINK]` token id.
pub(super) const THINK_CLOSE_TOKEN: i32 = 35;

/// Per-step cvec scales handed to `forward_backbone` via `Mistral5ExecView`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CvecStep {
    pub(super) add_scale: f32,
    pub(super) project_scale: f32,
}

/// Reasoning gate: tracks the last unbalanced `[THINK]` and the number of
/// reasoning tokens since it, deciding when `add` steering may activate.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct CvecGate {
    pub(super) add_scale: f32,
    pub(super) start: usize,
    pub(super) in_reasoning: bool,
    pub(super) t_think: usize,
    pub(super) current_add_scale: f32,
}

impl CvecGate {
    pub(super) fn new(add_scale: f32, start: usize) -> Self {
        Self {
            add_scale,
            start,
            in_reasoning: false,
            t_think: 0,
            current_add_scale: 0.0,
        }
    }

    fn recompute(&mut self) {
        self.current_add_scale = if self.in_reasoning && self.t_think >= self.start {
            self.add_scale
        } else {
            0.0
        };
    }

    /// Rebuilds `in_reasoning` from a whole prompt/history: the state left by
    /// the last unbalanced `[THINK]`/`[/THINK]`. `t_think` restarts and `add`
    /// stays off for the prefill itself.
    pub(super) fn ingest_prefill(&mut self, token_ids: &[i32]) {
        for &token in token_ids {
            match token {
                THINK_OPEN_TOKEN => self.in_reasoning = true,
                THINK_CLOSE_TOKEN => self.in_reasoning = false,
                _ => {}
            }
        }
        self.t_think = 0;
        self.current_add_scale = 0.0;
    }

    /// Feeds one already-consumed decode token.
    pub(super) fn ingest_decode(&mut self, token: i32) {
        match token {
            THINK_OPEN_TOKEN => {
                self.in_reasoning = true;
                self.t_think = 0;
            }
            THINK_CLOSE_TOKEN => self.in_reasoning = false,
            _ if self.in_reasoning => self.t_think = self.t_think.saturating_add(1),
            _ => {}
        }
        self.recompute();
    }
}

/// Device-resident cvec directions for the steered layer range plus scales.
/// Indexed by block number; entries outside the steered range (or for a mode
/// whose scale is zero) stay `None`.
pub(super) struct CvecRuntime {
    pub(super) add: Vec<Option<DeviceBuffer>>,
    pub(super) project: Vec<Option<DeviceBuffer>>,
    pub(super) layers_first: usize,
    pub(super) layers_last: usize,
    pub(super) hidden_size: usize,
    pub(super) add_scale: f32,
    pub(super) project_scale: f32,
}

impl CvecRuntime {
    #[inline]
    pub(super) fn in_range(&self, block_idx: usize) -> bool {
        (self.layers_first..=self.layers_last).contains(&block_idx)
    }

    #[inline]
    pub(super) fn add_dir(&self, block_idx: usize) -> Option<DevicePtr> {
        self.add.get(block_idx).and_then(|b| b.as_ref()).map(DevicePtr::from_buf)
    }

    #[inline]
    pub(super) fn project_dir(&self, block_idx: usize) -> Option<DevicePtr> {
        self.project
            .get(block_idx)
            .and_then(|b| b.as_ref())
            .map(DevicePtr::from_buf)
    }
}

/// Loads the cvec adapter named by `plan` (if any) and uploads the steered
/// directions to the device. Returns `None` when no path is configured or
/// when the path is given with both scales zero (nothing to steer).
pub(super) fn maybe_load_cvec(
    sess: &Session,
    plan: &SM70ExecutionPlan,
    expected_hidden: usize,
    num_blocks: usize,
    stream: OnecatStream,
) -> Result<Option<Arc<CvecRuntime>>> {
    let Some(path) = plan.cvec_path.clone() else {
        return Ok(None);
    };
    if plan.cvec_add_scale == 0.0 && plan.cvec_project_scale == 0.0 {
        warn!(
            cvec_path = ?path,
            "cvec path set but both add and project scales are zero; not loading"
        );
        return Ok(None);
    }
    ensure!(num_blocks > 0, "cvec: model has no blocks");
    let layers_first = plan.cvec_layers_first;
    let layers_last = plan.cvec_layers_last.unwrap_or(num_blocks - 1);
    ensure!(
        layers_first <= layers_last && layers_last < num_blocks,
        "cvec layer range {layers_first}:{layers_last} out of bounds for {num_blocks} blocks"
    );
    let file: CvecFile = onecat_weights::cvec::load_cvec_file(
        &path,
        expected_hidden,
        num_blocks,
    )
    .with_context(|| format!("failed to load cvec file '{}'", path.display()))?;
    for layer in layers_first..=layers_last {
        if plan.cvec_add_scale != 0.0 {
            ensure!(
                file.add.get(layer).is_some_and(Option::is_some),
                "cvec: missing add.{layer} for active add_scale"
            );
        }
        if plan.cvec_project_scale != 0.0 {
            ensure!(
                file.project.get(layer).is_some_and(Option::is_some),
                "cvec: missing project.{layer} for active project_scale"
            );
        }
    }
    let upload = |vec: &Vec<Option<Vec<f32>>>| -> Result<Vec<Option<DeviceBuffer>>> {
        let mut out: Vec<Option<DeviceBuffer>> = Vec::with_capacity(num_blocks);
        for layer in 0..num_blocks {
            let Some(values) = vec.get(layer) else {
                out.push(None);
                continue;
            };
            let Some(values) = values else {
                out.push(None);
                continue;
            };
            let buf = DeviceBuffer::alloc(sess, values.len() * std::mem::size_of::<f32>())?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), values, stream)?;
            out.push(Some(buf));
        }
        Ok(out)
    };
    // Only upload modes actually used; the other stays all-None.
    let add = if plan.cvec_add_scale != 0.0 {
        upload(&file.add)?
    } else {
        (0..num_blocks).map(|_| None).collect::<Vec<Option<DeviceBuffer>>>()
    };
    let project = if plan.cvec_project_scale != 0.0 {
        upload(&file.project)?
    } else {
        (0..num_blocks).map(|_| None).collect::<Vec<Option<DeviceBuffer>>>()
    };
    Ok(Some(Arc::new(CvecRuntime {
        add,
        project,
        layers_first,
        layers_last,
        hidden_size: expected_hidden,
        add_scale: plan.cvec_add_scale,
        project_scale: plan.cvec_project_scale,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_close_transitions() {
        let mut gate = CvecGate::new(1.5, 0);
        assert!(!gate.in_reasoning);
        gate.ingest_decode(THINK_OPEN_TOKEN);
        assert!(gate.in_reasoning);
        assert_eq!(gate.t_think, 0);
        gate.ingest_decode(100);
        assert_eq!(gate.t_think, 1);
        gate.ingest_decode(THINK_CLOSE_TOKEN);
        assert!(!gate.in_reasoning);
        assert_eq!(gate.current_add_scale, 0.0);
    }

    #[test]
    fn history_with_think_keeps_balance() {
        let mut gate = CvecGate::new(1.0, 0);
        gate.ingest_prefill(&[1, 34, 2, 3]);
        assert!(gate.in_reasoning);
        gate.ingest_decode(7);
        gate.ingest_decode(THINK_CLOSE_TOKEN);
        assert!(!gate.in_reasoning);
        // A closed think followed by a new open one re-enters reasoning.
        gate.ingest_decode(THINK_OPEN_TOKEN);
        assert!(gate.in_reasoning);
        assert_eq!(gate.t_think, 0);
    }

    #[test]
    fn prefill_ingest_last_unbalanced_and_resets_counter() {
        let mut gate = CvecGate::new(2.0, 1);
        gate.ingest_decode(THINK_OPEN_TOKEN);
        gate.ingest_decode(9);
        assert_eq!(gate.current_add_scale, 2.0);
        // Balanced open/close ends outside reasoning.
        gate.ingest_prefill(&[34, 35, 4]);
        assert!(!gate.in_reasoning);
        assert_eq!(gate.t_think, 0);
        assert_eq!(gate.current_add_scale, 0.0);
        // Trailing open think wins over an earlier close.
        gate.ingest_prefill(&[34, 35, 34, 4]);
        assert!(gate.in_reasoning);
        assert_eq!(gate.t_think, 0);
        assert_eq!(gate.current_add_scale, 0.0);
    }

    #[test]
    fn start_threshold_gates_add_scale() {
        let mut gate = CvecGate::new(3.0, 3);
        gate.ingest_decode(THINK_OPEN_TOKEN);
        assert_eq!(gate.current_add_scale, 0.0);
        gate.ingest_decode(1);
        gate.ingest_decode(2);
        assert_eq!(gate.t_think, 2);
        assert_eq!(gate.current_add_scale, 0.0);
        gate.ingest_decode(3);
        assert_eq!(gate.t_think, 3);
        assert_eq!(gate.current_add_scale, 3.0);
    }
}
