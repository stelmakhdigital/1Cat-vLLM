// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral 5 loop sidecar device runtime (P2, L3a).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::SM70ExecutionPlan;
use onecat_weights::loop_sidecar::load_loop_sidecar;

/// Device-resident loop sidecar for one rank. The workspace is sized for
/// `max_tokens` (the rank scratch capacity), so no request can outgrow it;
/// `pass_lora` is uploaded and validated in P2 and applied in P3.
pub(super) struct LoopSidecarRuntime {
    pub(super) entry_a: DeviceBuffer,
    pub(super) entry_b: DeviceBuffer,
    pub(super) norm_s: DeviceBuffer,
    pub(super) g_state: DeviceBuffer,
    pub(super) mixers: HashMap<usize, (DeviceBuffer, DeviceBuffer)>,
    pub(super) pass_lora: HashMap<usize, (DeviceBuffer, DeviceBuffer)>,
    /// `[max_tokens, hc, entry_rank]` FP32, zeroed at load.
    pub(super) workspace: DeviceBuffer,
    pub(super) core_start: usize,
    pub(super) core_end: usize,
    pub(super) mixer_blocks: Vec<usize>,
    pub(super) hc_count: usize,
    pub(super) hidden_size: usize,
    pub(super) entry_rank: usize,
    pub(super) mixer_rank: usize,
    pub(super) lora_rank: usize,
    pub(super) num_passes_trained: usize,
    pub(super) max_tokens: usize,
    /// Device staging for one `hc`-wide entry-write gate (`gate_for_pass` is
    /// strided in `g_state`, so the kernel's contiguous `[hc]` gate is staged
    /// here on the forward stream). Uploads take `&self`, so this is safe to
    /// reuse from the `Arc`-shared runtime.
    pub(super) gate_stage: DeviceBuffer,
    /// Host copy of `g_state` `[hc, num_passes_trained]` for gate extraction.
    pub(super) g_state_host: Vec<f32>,
}

impl LoopSidecarRuntime {
    /// Entry-write gate for `pass`: `g_state[s][pass]` for each stream `s`.
    /// Fails when `pass >= num_passes_trained` (caller must not request
    /// more passes than the sidecar was trained for).
    pub(super) fn gate_for_pass(&self, pass: usize) -> Result<Vec<f32>> {
        ensure!(
            pass < self.num_passes_trained,
            "loop sidecar gate pass {pass} >= num_passes_trained {}",
            self.num_passes_trained
        );
        let mut gate = Vec::with_capacity(self.hc_count);
        for s in 0..self.hc_count {
            let idx = s
                .checked_mul(self.num_passes_trained)
                .and_then(|base| base.checked_add(pass))
                .ok_or_else(|| anyhow::anyhow!("loop sidecar g_state index overflow"))?;
            gate.push(
                self.g_state_host
                    .get(idx)
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("loop sidecar g_state missing gate[{s}][{pass}]"))?,
            );
        }
        Ok(gate)
    }

    /// Stages `gate_for_pass(pass)` into `gate_stage` and returns its pointer
    /// for `OnecatLoopEntryWriteDesc::gate`. Fails (via `gate_for_pass`) when
    /// `pass >= num_passes_trained`.
    pub(super) fn stage_gate(&self, pass: usize, stream: OnecatStream) -> Result<DevicePtr> {
        let gate = self.gate_for_pass(pass)?;
        self.gate_stage
            .copy_from_host_slice(&gate, stream)
            .with_context(|| format!("failed to stage loop sidecar gate for pass {pass}"))?;
        Ok(DevicePtr::from_buf(&self.gate_stage))
    }

    #[inline]
    pub(super) fn entry_a_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.entry_a)
    }

    #[inline]
    pub(super) fn entry_b_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.entry_b)
    }

    #[inline]
    pub(super) fn norm_s_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.norm_s)
    }

    #[inline]
    pub(super) fn workspace_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.workspace)
    }

    #[inline]
    pub(super) fn mixer_ptrs(&self, block: usize) -> Option<(DevicePtr, DevicePtr)> {
        self.mixers
            .get(&block)
            .map(|(a, b)| (DevicePtr::from_buf(a), DevicePtr::from_buf(b)))
    }

    #[inline]
    pub(super) fn is_mixer_block(&self, block: usize) -> bool {
        self.mixer_blocks.contains(&block)
    }

    #[inline]
    pub(super) fn is_core_block(&self, block: usize) -> bool {
        (self.core_start..self.core_end).contains(&block)
    }
}

fn upload_f32(sess: &Session, values: &[f32], stream: OnecatStream, what: &str) -> Result<DeviceBuffer> {
    let buf = DeviceBuffer::alloc(sess, values.len() * std::mem::size_of::<f32>())?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), values, stream)
        .with_context(|| format!("failed to upload loop sidecar {what}"))?;
    Ok(buf)
}

/// Loads the loop sidecar named by `plan.loop_dir` and uploads it to the
/// device. Returns `None` when no loop directory is configured. Fails when
/// the requested `plan.loop_passes` exceeds `num_passes_trained` (gate
/// columns would not exist) or when `max_tokens` is zero.
pub(super) fn maybe_load_loop_sidecar(
    sess: &Session,
    plan: &SM70ExecutionPlan,
    hidden: usize,
    num_blocks: usize,
    max_tokens: usize,
    stream: OnecatStream,
) -> Result<Option<Arc<LoopSidecarRuntime>>> {
    let Some(dir) = plan.loop_dir.as_ref() else {
        return Ok(None);
    };
    ensure!(max_tokens > 0, "loop sidecar: max_tokens must be positive");
    let file = load_loop_sidecar(dir, hidden, num_blocks)
        .with_context(|| format!("failed to load loop sidecar from '{}'", dir.display()))?;
    ensure!(
        plan.loop_passes <= file.meta.num_passes_trained,
        "loop sidecar: requested loop_passes {} > num_passes_trained {}",
        plan.loop_passes,
        file.meta.num_passes_trained
    );
    let workspace_elems = max_tokens
        .checked_mul(file.meta.hc_count)
        .and_then(|n| n.checked_mul(file.meta.entry_rank))
        .ok_or_else(|| anyhow::anyhow!("loop sidecar workspace size overflow"))?;
    let workspace = DeviceBuffer::alloc(sess, workspace_elems * std::mem::size_of::<f32>())?;
    ops_mem::memset_async(
        DeviceMutPtr::from_buf(&workspace),
        0,
        workspace_elems * std::mem::size_of::<f32>(),
        stream,
    )?;
    let mut mixers = HashMap::with_capacity(file.meta.mixer_blocks.len());
    for (block, (a, b)) in &file.mixers {
        mixers.insert(
            *block,
            (
                upload_f32(sess, a, stream, &format!("mixer.{block}.a"))?,
                upload_f32(sess, b, stream, &format!("mixer.{block}.b"))?,
            ),
        );
    }
    let mut pass_lora = HashMap::with_capacity(file.pass_lora.len());
    for (block, (a, b)) in &file.pass_lora {
        pass_lora.insert(
            *block,
            (
                upload_f32(sess, a, stream, &format!("pass_lora.{block}.a"))?,
                upload_f32(sess, b, stream, &format!("pass_lora.{block}.b"))?,
            ),
        );
    }
    Ok(Some(Arc::new(LoopSidecarRuntime {
        entry_a: upload_f32(sess, &file.entry_a, stream, "workspace_entry.a")?,
        entry_b: upload_f32(sess, &file.entry_b, stream, "workspace_entry.b")?,
        norm_s: upload_f32(sess, &file.norm_s, stream, "workspace_entry.norm_s.weight")?,
        g_state: upload_f32(sess, &file.g_state, stream, "g_state")?,
        mixers,
        pass_lora,
        workspace,
        core_start: file.meta.core_start,
        core_end: file.meta.core_end,
        mixer_blocks: file.meta.mixer_blocks.clone(),
        hc_count: file.meta.hc_count,
        hidden_size: file.meta.hidden_size,
        entry_rank: file.meta.entry_rank,
        mixer_rank: file.meta.mixer_rank,
        lora_rank: file.meta.lora_rank,
        num_passes_trained: file.meta.num_passes_trained,
        max_tokens,
        gate_stage: DeviceBuffer::alloc(sess, file.meta.hc_count * std::mem::size_of::<f32>())?,
        g_state_host: file.g_state.clone(),
    })))
}
