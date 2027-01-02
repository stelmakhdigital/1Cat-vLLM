// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral 5 refusal-direction projection runtime (R2).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::SM70ExecutionPlan;
use onecat_weights::refusal::RefusalFile;
use tracing::warn;

/// Device-resident refusal directions for the manifest layer range, indexed
/// by block number; entries outside the range stay `None`.
pub(super) struct RefusalRuntime {
    pub(super) dirs: Vec<Option<DeviceBuffer>>,
    pub(super) layers_first: usize,
    pub(super) layers_last: usize,
    pub(super) scale: f32,
}

impl RefusalRuntime {
    #[inline]
    pub(super) fn in_range(&self, block_idx: usize) -> bool {
        (self.layers_first..=self.layers_last).contains(&block_idx)
    }

    #[inline]
    pub(super) fn dir(&self, block_idx: usize) -> Option<DevicePtr> {
        self.dirs
            .get(block_idx)
            .and_then(|b| b.as_ref())
            .map(DevicePtr::from_buf)
    }
}

/// Parses the `"FIRST:LAST"` manifest layer range, requiring `FIRST <= LAST`.
fn parse_layers(spec: &str) -> Result<(usize, usize)> {
    let (first, last) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("expected 'FIRST:LAST', got '{spec}'"))?;
    if first.is_empty() || last.is_empty() || last.contains(':') {
        anyhow::bail!("expected 'FIRST:LAST', got '{spec}'");
    }
    let first: usize = first
        .parse()
        .with_context(|| format!("invalid first layer '{first}' in '{spec}'"))?;
    let last: usize = last
        .parse()
        .with_context(|| format!("invalid last layer '{last}' in '{spec}'"))?;
    if first > last {
        anyhow::bail!("refusal layers range '{spec}' has first > last");
    }
    Ok((first, last))
}

/// Loads the refusal adapter named by `plan` and uploads the directions to
/// the device. Returns `None` when no path is configured or when the path is
/// given with scale zero (nothing to project). Applies on every boundary
/// read, prefill and decode alike (no reasoning gate).
pub(super) fn maybe_load_refusal(
    sess: &Session,
    plan: &SM70ExecutionPlan,
    expected_hidden: usize,
    num_blocks: usize,
    stream: OnecatStream,
) -> Result<Option<Arc<RefusalRuntime>>> {
    let Some(path) = plan.refusal_path.clone() else {
        return Ok(None);
    };
    if plan.refusal_scale == 0.0 {
        warn!(
            refusal_path = ?path,
            "refusal path set but scale is zero; not loading"
        );
        return Ok(None);
    }
    ensure!(num_blocks > 0, "refusal: model has no blocks");
    let file: RefusalFile = onecat_weights::refusal::load_refusal_file(
        &path,
        expected_hidden,
        num_blocks,
    )
    .with_context(|| format!("failed to load refusal file '{}'", path.display()))?;
    let (layers_first, layers_last) = parse_layers(&file.manifest.layers)?;
    ensure!(
        layers_first <= layers_last && layers_last < num_blocks,
        "refusal layer range {layers_first}:{layers_last} out of bounds for {num_blocks} blocks"
    );
    for layer in layers_first..=layers_last {
        ensure!(
            file.dirs.get(layer).is_some_and(Option::is_some),
            "refusal: missing refusal.{layer} in manifest range {layers_first}:{layers_last}"
        );
    }
    let mut dirs: Vec<Option<DeviceBuffer>> = Vec::with_capacity(num_blocks);
    for layer in 0..num_blocks {
        let Some(values) = file.dirs.get(layer).and_then(|v| v.as_ref()) else {
            dirs.push(None);
            continue;
        };
        let buf = DeviceBuffer::alloc(sess, values.len() * std::mem::size_of::<f32>())?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), values, stream)?;
        dirs.push(Some(buf));
    }
    Ok(Some(Arc::new(RefusalRuntime {
        dirs,
        layers_first,
        layers_last,
        scale: plan.refusal_scale,
    })))
}
