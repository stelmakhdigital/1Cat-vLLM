// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral 5 looped-sidecar boundary hooks (P2, L3c).
// Pure safe Rust (zero unsafe, zero production unwrap/expect). Split from
// `layers.rs` to keep that file under its 850-LOC allowlist cap.

use anyhow::Result;
use onecat_ops::loop_math as ops_loop;
use onecat_ops::{
    DeviceMutPtr, OnecatLoopEntryReadDesc, OnecatLoopEntryWriteDesc, OnecatLoopMixerDesc,
    OnecatStream,
};

use super::layers::WideReadPair;
use super::types::Mistral5ExecView;

impl Mistral5ExecView<'_> {
    /// Entry write for the last core visit of a pass (`b_idx + 1 == core_end`):
    /// snapshots `reads.o1` (the boundary after this visit's final
    /// `wide_res_ar_step`, i.e. the first core visit of `pass + 1`, or the
    /// final readout when this is the last core visit of the final pass) into
    /// the sidecar workspace with gate `g_state[s][pass_idx]`. No-op when no
    /// sidecar is loaded or the visit is not a pass-final core visit.
    pub(super) fn apply_loop_entry_write(
        &self,
        b_idx: usize,
        pass_idx: usize,
        reads: &WideReadPair,
        num_tokens: i32,
        h: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(rt) = self.loop_sidecar else {
            return Ok(());
        };
        if !rt.is_core_block(b_idx) || rt.core_end == rt.core_start || b_idx + 1 != rt.core_end
            || reads.o1.is_null()
        {
            return Ok(());
        }
        let gate = rt.stage_gate(pass_idx, stream)?;
        let desc = OnecatLoopEntryWriteDesc {
            hidden: reads.o1.as_mut_ptr(),
            a: rt.entry_a_ptr().as_ptr(),
            norm_s: rt.norm_s_ptr().as_ptr(),
            gate: gate.as_typed_ptr::<f32>(),
            workspace: DeviceMutPtr::from_buf(&rt.workspace).as_mut_ptr(),
            num_tokens,
            hidden_size: h,
            hc: rt.hc_count as i32,
            rank: rt.entry_rank as i32,
        };
        ops_loop::loop_entry_write_fp16(&desc, stream)
    }

    /// Entry read for the first core visit of a pass `> 0`: folds the
    /// workspace written by the previous pass into `reads.o1` (the FFN read
    /// produced by this visit's first `wide_res_ar_step`). No-op when no
    /// sidecar is loaded, on pass 0 (workspace not yet written), or on any
    /// visit other than the first core visit of the pass.
    pub(super) fn apply_loop_entry_read(
        &self,
        b_idx: usize,
        pass_idx: usize,
        reads: &WideReadPair,
        num_tokens: i32,
        h: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(rt) = self.loop_sidecar else {
            return Ok(());
        };
        if pass_idx == 0 || b_idx != rt.core_start || !rt.is_core_block(b_idx) || reads.o1.is_null()
        {
            return Ok(());
        }
        let desc = OnecatLoopEntryReadDesc {
            hidden: reads.o1.as_mut_ptr(),
            b: rt.entry_b_ptr().as_ptr(),
            workspace: rt.workspace_ptr().as_ptr(),
            num_tokens,
            hidden_size: h,
            hc: rt.hc_count as i32,
            rank: rt.entry_rank as i32,
        };
        ops_loop::loop_entry_read_fp16(&desc, stream)
    }

    /// Mixer on `mixer_blocks`, after the visit's final `wide_res_ar_step`
    /// (callers place it after refusal/cvec, before the boundary dump).
    /// No-op when no sidecar is loaded or the block is not a mixer block.
    pub(super) fn apply_loop_mixer(
        &self,
        b_idx: usize,
        reads: &WideReadPair,
        num_tokens: i32,
        h: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(rt) = self.loop_sidecar else {
            return Ok(());
        };
        if !rt.is_mixer_block(b_idx) || reads.o1.is_null() {
            return Ok(());
        }
        let Some((a, b)) = rt.mixer_ptrs(b_idx) else {
            return Ok(());
        };
        let desc = OnecatLoopMixerDesc {
            hidden: reads.o1.as_mut_ptr(),
            a: a.as_ptr(),
            b: b.as_ptr(),
            num_tokens,
            hidden_size: h,
            rank: rt.mixer_rank as i32,
        };
        ops_loop::loop_mixer_fp16(&desc, stream)
    }

}
