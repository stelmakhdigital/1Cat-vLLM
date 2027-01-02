// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 cvec activation dump (P3 extraction).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).
//
// Writes FP16 boundary activations (`d_norm1` for non-final blocks, `d_hidden`
// for the last block) plus `index.json` when `ONECAT_CVEC_DUMP_DIR` is set
// (rank 0 only, armed only from `prepare_step` so graph capture never dumps).

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, OnecatStream};
use tracing::warn;

/// One recorded `dump_boundary` call, serialized into `index.json`.
pub(super) struct DumpEntry {
    pub(super) step: u64,
    pub(super) kind: &'static str, // "prefill" | "decode"
    pub(super) block: usize,
    pub(super) rows: usize,
    pub(super) first_row: usize,
    pub(super) token_ids: Vec<i32>,
}

pub(super) struct DumpState {
    step: u64,
    entries: Vec<DumpEntry>,
}

pub(super) struct CvecDump {
    dir: PathBuf,
    hidden: usize,
    inner: Mutex<DumpState>,
}

/// `(kind, first_row, rows)` for a boundary of `num_tokens` rows: prefill keeps
/// only the last token's row, decode keeps every row.
fn selection(num_tokens: i32, is_prefill: bool) -> (&'static str, usize, usize) {
    if is_prefill {
        ("prefill", (num_tokens - 1) as usize, 1)
    } else {
        ("decode", 0, num_tokens as usize)
    }
}

fn file_name(step: u64, kind: &str) -> String {
    format!("step_{step:06}_{kind}.bin")
}

impl CvecDump {
    /// Builds the dump from `ONECAT_CVEC_DUMP_DIR` on rank 0 only; `None`
    /// (zero work in normal runs) when unset/empty, on other ranks, or when
    /// the directory cannot be created.
    pub(super) fn from_env(rank: usize, hidden: usize) -> Option<Self> {
        if rank != 0 || hidden == 0 {
            return None;
        }
        let dir = std::env::var_os("ONECAT_CVEC_DUMP_DIR").filter(|v| !v.is_empty())?;
        let dir = PathBuf::from(dir);
        if let Err(err) = std::fs::create_dir_all(&dir) {
            warn!(dir = %dir.display(), %err, "cvec dump: cannot create dir; dump disabled");
            return None;
        }
        Some(Self {
            dir,
            hidden,
            inner: Mutex::new(DumpState {
                step: 0,
                entries: Vec::new(),
            }),
        })
    }

    /// Copies `[num_tokens, hidden]` FP16 from `buf`, syncs the stream, and
    /// records the selected rows as `{dir}/block_{b:02}/step_{step:06}_{kind}.bin`
    /// plus a full `index.json` rewrite. Called only while armed (see runner).
    pub(super) fn dump_boundary(
        &self,
        buf: &DeviceBuffer,
        num_tokens: i32,
        hidden: usize,
        is_prefill: bool,
        block: usize,
        token_ids: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(num_tokens > 0, "cvec dump: num_tokens must be positive");
        ensure!(hidden > 0, "cvec dump: hidden must be positive");
        ensure!(
            hidden == self.hidden,
            "cvec dump: hidden {hidden} != configured {}",
            self.hidden
        );
        let total = (num_tokens as usize)
            .checked_mul(hidden)
            .context("cvec dump: num_tokens*hidden overflow")?;
        let mut host = vec![0u16; total];
        buf.copy_to_host_slice(&mut host, stream)?;
        ops_mem::stream_sync(stream)?;
        self.record(&host, num_tokens, hidden, is_prefill, block, token_ids)
    }

    /// Host-side recording used by `dump_boundary` (and unit tests): selects
    /// rows, writes the `.bin` (little-endian u16) and rewrites `index.json`.
    pub(super) fn record(
        &self,
        host: &[u16],
        num_tokens: i32,
        hidden: usize,
        is_prefill: bool,
        block: usize,
        token_ids: &[i32],
    ) -> Result<()> {
        ensure!(num_tokens > 0, "cvec dump: num_tokens must be positive");
        ensure!(hidden > 0, "cvec dump: hidden must be positive");
        let (kind, first_row, rows) = selection(num_tokens, is_prefill);
        let end = first_row
            .checked_add(rows)
            .and_then(|r| r.checked_mul(hidden))
            .context("cvec dump: row range overflow")?;
        let row = first_row
            .checked_mul(hidden)
            .context("cvec dump: first_row*hidden overflow")?;
        ensure!(
            host.len() >= end,
            "cvec dump: host slice {} elements < {end} for {num_tokens} rows x {hidden}",
            host.len()
        );
        let mut state = self
            .inner
            .lock()
            .map_err(|_| anyhow!("cvec dump mutex poisoned"))?;
        let step = state.step;
        let block_dir = self.dir.join(format!("block_{block:02}"));
        std::fs::create_dir_all(&block_dir)
            .with_context(|| format!("cvec dump: cannot create {}", block_dir.display()))?;
        let mut bytes = Vec::with_capacity(rows * hidden * 2);
        for &value in &host[row..end] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let path = block_dir.join(file_name(step, kind));
        std::fs::write(&path, bytes)
            .with_context(|| format!("cvec dump: cannot write {}", path.display()))?;
        state.entries.push(DumpEntry {
            step,
            kind,
            block,
            rows,
            first_row,
            token_ids: token_ids.to_vec(),
        });
        state.step = step.checked_add(1).context("cvec dump: step overflow")?;
        let index = serde_json::json!({
            "hidden_size": self.hidden,
            "entries": state.entries.iter().map(|e| serde_json::json!({
                "step": e.step,
                "kind": e.kind,
                "block": e.block,
                "rows": e.rows,
                "first_row": e.first_row,
                "token_ids": e.token_ids,
            })).collect::<Vec<_>>(),
        });
        let index_path = self.dir.join("index.json");
        std::fs::write(&index_path, serde_json::to_string_pretty(&index)?)
            .with_context(|| format!("cvec dump: cannot write {}", index_path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_prefill_last_row_decode_all_rows() {
        assert_eq!(selection(5, true), ("prefill", 4, 1));
        assert_eq!(selection(1, true), ("prefill", 0, 1));
        assert_eq!(selection(3, false), ("decode", 0, 3));
    }

    #[test]
    fn dump_file_name_format() {
        assert_eq!(file_name(7, "prefill"), "step_000007_prefill.bin");
        assert_eq!(file_name(42, "decode"), "step_000042_decode.bin");
    }

    #[test]
    fn record_writes_bin_and_index_json() {
        let dir = std::env::temp_dir().join(format!("onecat-cvec-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dump = CvecDump {
            dir: dir.clone(),
            hidden: 4,
            inner: std::sync::Mutex::new(DumpState {
                step: 0,
                entries: Vec::new(),
            }),
        };
        // Prefill: only the last row (9..12) is kept.
        dump.record(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            3,
            4,
            true,
            2,
            &[101, 102, 103],
        )
        .unwrap();
        let bin = std::fs::read(dir.join("block_02/step_000000_prefill.bin")).unwrap();
        let mut expected = Vec::new();
        for v in [9u16, 10, 11, 12] {
            expected.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(bin, expected);
        // Decode: all rows kept, step increments.
        dump.record(&[20, 21, 22, 23, 24, 25, 26, 27], 2, 4, false, 0, &[20, 21])
            .unwrap();
        assert_eq!(
            std::fs::read(dir.join("block_00/step_000001_decode.bin")).unwrap().len(),
            8 * 2
        );
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap();
        assert_eq!(index["hidden_size"], 4);
        let entries = index["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["step"], 0);
        assert_eq!(entries[0]["kind"], "prefill");
        assert_eq!(entries[0]["block"], 2);
        assert_eq!(entries[0]["first_row"], 2);
        assert_eq!(entries[0]["rows"], 1);
        assert_eq!(entries[0]["token_ids"], serde_json::json!([101, 102, 103]));
        assert_eq!(entries[1]["step"], 1);
        assert_eq!(entries[1]["kind"], "decode");
        assert_eq!(entries[1]["first_row"], 0);
        assert_eq!(entries[1]["rows"], 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
