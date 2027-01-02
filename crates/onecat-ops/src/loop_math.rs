// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for Looped-Mistral5 entry/mixer ops (P2).
// Null `hidden` input is a no-op (Ok) without launching, mirroring cvec's
// null-direction guard; all other validation lives in the C ABI layer.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatLoopEntryReadDesc, OnecatLoopEntryWriteDesc, OnecatLoopMixerDesc,
    OnecatStream,
};
use onecat_sys::{check, ffi};

#[inline]
pub fn loop_entry_write_fp16(
    desc: &OnecatLoopEntryWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    if desc.hidden.is_null() {
        return Ok(());
    }
    check(unsafe { ffi::onecat_loop_entry_write_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_entry_read_fp16(
    desc: &OnecatLoopEntryReadDesc,
    stream: OnecatStream,
) -> Result<()> {
    if desc.hidden.is_null() {
        return Ok(());
    }
    check(unsafe { ffi::onecat_loop_entry_read_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_mixer_fp16(
    desc: &OnecatLoopMixerDesc,
    stream: OnecatStream,
) -> Result<()> {
    if desc.hidden.is_null() {
        return Ok(());
    }
    check(unsafe { ffi::onecat_loop_mixer_fp16(desc, stream) })?;
    Ok(())
}
