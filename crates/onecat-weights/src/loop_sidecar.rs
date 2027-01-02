// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral 5 looped sidecar (`looped-mistral5-v1`) loader.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::format::{FNV1A_64_BASIS, fnv1a_64_update};
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

/// Format tag recorded in `loop_sidecar.json`.
pub const LOOP_SIDECAR_FORMAT: &str = "looped-mistral5-v1";
/// Expected hyper-connection stream count.
pub const LOOP_SIDECAR_HC_COUNT: usize = 3;
/// Expected workspace entry rank.
pub const LOOP_SIDECAR_ENTRY_RANK: usize = 128;
/// Expected mixer rank.
pub const LOOP_SIDECAR_MIXER_RANK: usize = 128;
/// Expected per-pass LoRA rank.
pub const LOOP_SIDECAR_LORA_RANK: usize = 16;

/// Validated `loop_sidecar.json` manifest. `baked_scale` is informational
/// only: entry/mixer directions are raw tensors and no scale is applied.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopSidecarMeta {
    pub format: String,
    pub core_start: usize,
    pub core_end: usize,
    pub mixer_blocks: Vec<usize>,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    pub lora_rank: usize,
    pub num_passes_trained: usize,
    pub digest: String,
    pub baked_scale: f32,
}

/// A loaded loop sidecar. All tensors are decoded FP32 host values.
/// `mixers` / `pass_lora` are keyed by block index; `pass_lora` is loaded
/// and validated in P2 and applied in P3.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopSidecarFile {
    pub meta: LoopSidecarMeta,
    /// `workspace_entry.a` `[entry_rank, hidden]`.
    pub entry_a: Vec<f32>,
    /// `workspace_entry.b` `[hidden, entry_rank]`.
    pub entry_b: Vec<f32>,
    /// `workspace_entry.norm_s.weight` `[hc, hidden]`.
    pub norm_s: Vec<f32>,
    /// `g_state` `[hc, num_passes_trained]` (row-major: `g_state[s][pass]`).
    pub g_state: Vec<f32>,
    /// `mixer.<block>.a` / `.b` per mixer block.
    pub mixers: BTreeMap<usize, (Vec<f32>, Vec<f32>)>,
    /// `pass_lora.<block>.a` / `.b` per block present in the file.
    pub pass_lora: BTreeMap<usize, (Vec<f32>, Vec<f32>)>,
}

#[derive(Debug, Deserialize)]
struct RawLoopSidecarMeta {
    format: String,
    core_start: usize,
    core_end: usize,
    mixer_blocks: Vec<usize>,
    hc_count: usize,
    hidden_size: usize,
    entry_rank: usize,
    mixer_rank: usize,
    lora_rank: usize,
    num_passes_trained: usize,
    digest: String,
    #[serde(default = "default_baked_scale")]
    baked_scale: f32,
}

fn default_baked_scale() -> f32 {
    1.0
}

fn parse_meta(raw_json: &str) -> Result<LoopSidecarMeta> {
    let raw: RawLoopSidecarMeta =
        serde_json::from_str(raw_json).context("failed to parse loop_sidecar.json")?;
    if raw.format != LOOP_SIDECAR_FORMAT {
        bail!(
            "unsupported loop sidecar format '{}' (expected '{LOOP_SIDECAR_FORMAT}')",
            raw.format
        );
    }
    ensure!(
        raw.hidden_size > 0,
        "loop sidecar manifest has hidden_size == 0"
    );
    ensure!(
        raw.hc_count == LOOP_SIDECAR_HC_COUNT,
        "loop sidecar hc_count {} != expected {LOOP_SIDECAR_HC_COUNT}",
        raw.hc_count
    );
    ensure!(
        raw.entry_rank == LOOP_SIDECAR_ENTRY_RANK,
        "loop sidecar entry_rank {} != expected {LOOP_SIDECAR_ENTRY_RANK}",
        raw.entry_rank
    );
    ensure!(
        raw.mixer_rank == LOOP_SIDECAR_MIXER_RANK,
        "loop sidecar mixer_rank {} != expected {LOOP_SIDECAR_MIXER_RANK}",
        raw.mixer_rank
    );
    ensure!(
        raw.lora_rank == LOOP_SIDECAR_LORA_RANK,
        "loop sidecar lora_rank {} != expected {LOOP_SIDECAR_LORA_RANK}",
        raw.lora_rank
    );
    ensure!(
        raw.num_passes_trained > 0,
        "loop sidecar num_passes_trained == 0"
    );
    ensure!(
        raw.core_start < raw.core_end,
        "loop sidecar core window is empty: core_start {} >= core_end {}",
        raw.core_start,
        raw.core_end
    );
    ensure!(
        !raw.digest.trim().is_empty(),
        "loop sidecar manifest has empty digest"
    );
    ensure!(
        raw.baked_scale.is_finite(),
        "loop sidecar manifest has non-finite baked_scale {}",
        raw.baked_scale
    );
    let mut sorted = raw.mixer_blocks.clone();
    sorted.sort_unstable();
    ensure!(
        sorted.windows(2).all(|w| w[0] < w[1]),
        "loop sidecar mixer_blocks {:?} contain duplicates",
        raw.mixer_blocks
    );
    for &block in &raw.mixer_blocks {
        ensure!(
            (raw.core_start..raw.core_end).contains(&block),
            "loop sidecar mixer_blocks entry {block} outside core {}..{}",
            raw.core_start,
            raw.core_end
        );
    }
    Ok(LoopSidecarMeta {
        format: raw.format,
        core_start: raw.core_start,
        core_end: raw.core_end,
        mixer_blocks: sorted,
        hc_count: raw.hc_count,
        hidden_size: raw.hidden_size,
        entry_rank: raw.entry_rank,
        mixer_rank: raw.mixer_rank,
        lora_rank: raw.lora_rank,
        num_passes_trained: raw.num_passes_trained,
        digest: raw.digest,
        baked_scale: raw.baked_scale,
    })
}

/// Parses a digest as `u64`: hex (optionally `0x`-prefixed, bare hex if it
/// contains a-f) or decimal. Mirrors the cvec loader.
fn parse_digest(text: &str) -> Result<u64> {
    let trimmed = text.trim();
    let hex = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X"));
    match hex {
        Some(hex) => u64::from_str_radix(hex, 16)
            .with_context(|| format!("invalid hex loop sidecar digest '{text}'")),
        None if trimmed.bytes().any(|b| b.is_ascii_hexdigit() && !b.is_ascii_digit()) => {
            u64::from_str_radix(trimmed, 16)
                .with_context(|| format!("invalid hex loop sidecar digest '{text}'"))
        }
        None => trimmed
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("invalid loop sidecar digest '{text}'")),
    }
}

fn decode_fp32_le(name: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("tensor '{name}' byte length {} is not a multiple of 4", bytes.len());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn checked_shape(name: &str, shape: &[usize], expected: &[usize]) -> Result<()> {
    ensure!(
        shape == expected,
        "loop sidecar tensor '{name}' has shape {shape:?} (expected {expected:?})"
    );
    Ok(())
}

fn expected_byte_len(name: &str, shape: &[usize]) -> Result<usize> {
    if shape.is_empty() {
        bail!("loop sidecar tensor '{name}' has an empty shape");
    }
    shape
        .iter()
        .copied()
        .fold(Some(1usize), |acc, dim| acc.and_then(|v| v.checked_mul(dim)))
        .ok_or_else(|| anyhow::anyhow!("loop sidecar tensor '{name}' element count overflows"))
        .and_then(|count| {
            count
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| anyhow::anyhow!("loop sidecar tensor '{name}' byte length overflows"))
        })
}

/// Loads `loop_sidecar.json` + `loop_sidecar.safetensors` from `dir`.
///
/// Validates format/ranks/hc, the core window against `expected_num_blocks`
/// (`core_end <= expected_num_blocks`, so `core_end > 40` for a 40-block
/// model is rejected), mixer blocks inside the core, every tensor's FP32
/// dtype/shape, presence of all required tensors, and the FNV-1a-64 digest
/// over raw tensor bytes in lexicographic name order followed by LE `u64`
/// `hidden_size` and LE `u64` `num_blocks`.
pub fn load_loop_sidecar(
    dir: &Path,
    expected_hidden: usize,
    expected_num_blocks: usize,
) -> Result<LoopSidecarFile> {
    ensure!(
        expected_hidden > 0 && expected_num_blocks > 0,
        "invalid expected geometry hidden={expected_hidden} num_blocks={expected_num_blocks}"
    );
    let manifest_path = dir.join("loop_sidecar.json");
    let raw_json = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read loop sidecar manifest '{}'", manifest_path.display()))?;
    let meta = parse_meta(&raw_json)?;
    ensure!(
        meta.hidden_size == expected_hidden,
        "loop sidecar hidden_size {} != expected {expected_hidden}",
        meta.hidden_size
    );
    ensure!(
        meta.core_end <= expected_num_blocks,
        "loop sidecar core_end {} exceeds num_blocks {expected_num_blocks}",
        meta.core_end
    );

    let st_path = dir.join("loop_sidecar.safetensors");
    let source = SafetensorsSource::open(&st_path)
        .with_context(|| format!("failed to open loop sidecar safetensors '{}'", st_path.display()))?;
    let h = meta.hidden_size;
    let mut names: Vec<&str> = source.tensor_names();
    names.sort_unstable();

    let mut entry_a: Option<Vec<f32>> = None;
    let mut entry_b: Option<Vec<f32>> = None;
    let mut norm_s: Option<Vec<f32>> = None;
    let mut g_state: Option<Vec<f32>> = None;
    let mut mixers: BTreeMap<usize, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
    let mut pass_lora: BTreeMap<usize, (Vec<f32>, Vec<f32>)> = BTreeMap::new();

    // Read each tensor once: raw bytes feed the digest, decoded values the file.
    let mut digest_state = FNV1A_64_BASIS;
    for name in &names {
        // Classify and validate the expected shape before touching data.
        enum Slot {
            EntryA,
            EntryB,
            NormS,
            GState,
            MixerA(usize),
            MixerB(usize),
            LoRaA(usize),
            LoRaB(usize),
        }
        let slot = if *name == "workspace_entry.a" {
            Slot::EntryA
        } else if *name == "workspace_entry.b" {
            Slot::EntryB
        } else if *name == "workspace_entry.norm_s.weight" {
            Slot::NormS
        } else if *name == "g_state" {
            Slot::GState
        } else if let Some(rest) = name.strip_prefix("mixer.") {
            let (block, kind) = rest
                .rsplit_once('.')
                .ok_or_else(|| anyhow::anyhow!("malformed loop sidecar tensor '{name}'"))?;
            let block: usize = block
                .parse()
                .with_context(|| format!("invalid block index in loop sidecar tensor '{name}'"))?;
            if !meta.mixer_blocks.contains(&block) {
                bail!(
                    "loop sidecar tensor '{name}' for mixer block {block} not listed in mixer_blocks {:?}",
                    meta.mixer_blocks
                );
            }
            match kind {
                "a" => Slot::MixerA(block),
                "b" => Slot::MixerB(block),
                _ => bail!("unexpected loop sidecar tensor '{name}'"),
            }
        } else if let Some(rest) = name.strip_prefix("pass_lora.") {
            let (block, kind) = rest
                .rsplit_once('.')
                .ok_or_else(|| anyhow::anyhow!("malformed loop sidecar tensor '{name}'"))?;
            let block: usize = block
                .parse()
                .with_context(|| format!("invalid block index in loop sidecar tensor '{name}'"))?;
            ensure!(
                block < expected_num_blocks,
                "loop sidecar tensor '{name}' block {block} >= num_blocks {expected_num_blocks}"
            );
            match kind {
                "a" => Slot::LoRaA(block),
                "b" => Slot::LoRaB(block),
                _ => bail!("unexpected loop sidecar tensor '{name}'"),
            }
        } else {
            bail!("unexpected loop sidecar tensor '{name}'");
        };
        let expected = match &slot {
            Slot::EntryA => vec![meta.entry_rank, h],
            Slot::EntryB => vec![h, meta.entry_rank],
            Slot::NormS => vec![meta.hc_count, h],
            Slot::GState => vec![meta.hc_count, meta.num_passes_trained],
            Slot::MixerA(_) => vec![meta.mixer_rank, h],
            Slot::MixerB(_) => vec![h, meta.mixer_rank],
            Slot::LoRaA(_) => vec![meta.lora_rank, h],
            Slot::LoRaB(_) => vec![h, meta.lora_rank],
        };
        let tensor_meta = source
            .meta(name)
            .ok_or_else(|| anyhow::anyhow!("loop sidecar tensor '{name}' missing from header"))?;
        ensure!(
            tensor_meta.dtype == SourceDtype::F32,
            "loop sidecar tensor '{name}' has dtype {:?} (expected F32)",
            tensor_meta.dtype
        );
        checked_shape(name, &tensor_meta.shape, &expected)?;
        let want_bytes = expected_byte_len(name, &expected)?;
        ensure!(
            tensor_meta.byte_len == want_bytes,
            "loop sidecar tensor '{name}' byte_len {} != {want_bytes}",
            tensor_meta.byte_len
        );
        let bytes = source.read_tensor_vec(name)?;
        ensure!(
            bytes.len() == tensor_meta.byte_len,
            "loop sidecar tensor '{name}' read {} bytes, expected {}",
            bytes.len(),
            tensor_meta.byte_len
        );
        digest_state = fnv1a_64_update(digest_state, &bytes);
        let values = decode_fp32_le(name, &bytes)?;
        let store = |slot: &mut Option<Vec<f32>>, label: &str, values: Vec<f32>| -> Result<()> {
            if slot.is_some() {
                bail!("duplicate loop sidecar tensor '{label}'");
            }
            *slot = Some(values);
            Ok(())
        };
        match slot {
            Slot::EntryA => store(&mut entry_a, name, values)?,
            Slot::EntryB => store(&mut entry_b, name, values)?,
            Slot::NormS => store(&mut norm_s, name, values)?,
            Slot::GState => store(&mut g_state, name, values)?,
            Slot::MixerA(block) => assign_half(&mut mixers, block, true, values, name)?,
            Slot::MixerB(block) => assign_half(&mut mixers, block, false, values, name)?,
            Slot::LoRaA(block) => assign_half(&mut pass_lora, block, true, values, name)?,
            Slot::LoRaB(block) => assign_half(&mut pass_lora, block, false, values, name)?,
        }
    }
    digest_state =
        fnv1a_64_update(digest_state, &u64::try_from(h)?.to_le_bytes());
    digest_state =
        fnv1a_64_update(digest_state, &u64::try_from(expected_num_blocks)?.to_le_bytes());
    let expected_digest = parse_digest(&meta.digest)?;
    ensure!(
        digest_state == expected_digest,
        "loop sidecar digest mismatch: computed {:#018x}, manifest '{}'",
        digest_state,
        meta.digest
    );

    let entry_a = entry_a.ok_or_else(|| anyhow::anyhow!("loop sidecar missing 'workspace_entry.a'"))?;
    let entry_b = entry_b.ok_or_else(|| anyhow::anyhow!("loop sidecar missing 'workspace_entry.b'"))?;
    let norm_s = norm_s.ok_or_else(|| {
        anyhow::anyhow!("loop sidecar missing 'workspace_entry.norm_s.weight'")
    })?;
    let g_state = g_state.ok_or_else(|| anyhow::anyhow!("loop sidecar missing 'g_state'"))?;
    for &block in &meta.mixer_blocks {
        let (a, b) = mixers
            .get(&block)
            .ok_or_else(|| anyhow::anyhow!("loop sidecar missing mixer.{block}.* tensors"))?;
        ensure!(
            !a.is_empty() && !b.is_empty(),
            "loop sidecar mixer block {block} is incomplete"
        );
    }
    for (block, (a, b)) in &pass_lora {
        ensure!(
            !a.is_empty() && !b.is_empty(),
            "loop sidecar pass_lora block {block} is incomplete"
        );
    }
    Ok(LoopSidecarFile {
        meta,
        entry_a,
        entry_b,
        norm_s,
        g_state,
        mixers,
        pass_lora,
    })
}

/// Stores one half (`a` or `b`) of a mixer/pass_lora pair, inserting an
/// empty pair on first sight and rejecting a second write to the same half
/// (shapes are non-empty, so an empty slot means "not yet written").
fn assign_half(
    map: &mut BTreeMap<usize, (Vec<f32>, Vec<f32>)>,
    block: usize,
    is_a: bool,
    values: Vec<f32>,
    name: &str,
) -> Result<()> {
    let entry = map.entry(block).or_insert_with(|| (Vec::new(), Vec::new()));
    let slot = if is_a { &mut entry.0 } else { &mut entry.1 };
    ensure!(slot.is_empty(), "duplicate loop sidecar tensor '{name}'");
    *slot = values;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "onecat_loop_sidecar_{tag}_{}_{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_st(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<u8>)>) {
        let mut hdr = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, (shape, bytes)) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            hdr.insert(
                name.clone(),
                serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()] }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    fn fp32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn zeros(rows: usize, cols: usize) -> (Vec<usize>, Vec<u8>) {
        (vec![rows, cols], fp32_bytes(&vec![0.0f32; rows * cols]))
    }

    /// Builds the synthetic fixture tensors for hidden=8, 40 blocks,
    /// core 14..30, mixer block 20, 2 trained passes. Returns the map plus
    /// a manifest value whose digest is computed over the map.
    fn fixture_tensors() -> BTreeMap<String, (Vec<usize>, Vec<u8>)> {
        let mut t = BTreeMap::new();
        t.insert("workspace_entry.a".into(), zeros(128, 8));
        t.insert("workspace_entry.b".into(), zeros(8, 128));
        t.insert("workspace_entry.norm_s.weight".into(), zeros(3, 8));
        t.insert("g_state".into(), zeros(3, 2));
        t.insert("mixer.20.a".into(), zeros(128, 8));
        t.insert("mixer.20.b".into(), zeros(8, 128));
        for block in 14..30 {
            t.insert(format!("pass_lora.{block}.a"), zeros(16, 8));
            t.insert(format!("pass_lora.{block}.b"), zeros(8, 16));
        }
        t
    }

    fn manifest_value(tensors: &BTreeMap<String, (Vec<usize>, Vec<u8>)>) -> serde_json::Value {
        let mut state = FNV1A_64_BASIS;
        for (_, (_, bytes)) in tensors {
            state = fnv1a_64_update(state, bytes);
        }
        state = fnv1a_64_update(state, &8u64.to_le_bytes());
        state = fnv1a_64_update(state, &40u64.to_le_bytes());
        serde_json::json!({
            "format": "looped-mistral5-v1",
            "core_start": 14,
            "core_end": 30,
            "mixer_blocks": [20],
            "hc_count": 3,
            "hidden_size": 8,
            "entry_rank": 128,
            "mixer_rank": 128,
            "lora_rank": 16,
            "num_passes_trained": 2,
            "digest": format!("{state:#018x}"),
            "baked_scale": 1.0,
        })
    }

    fn write_fixture(dir: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<u8>)>, manifest: &serde_json::Value) {
        std::fs::write(dir.join("loop_sidecar.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
        write_st(&dir.join("loop_sidecar.safetensors"), tensors);
    }

    #[test]
    fn loads_ok_synthetic_sidecar() {
        let tmp = TempDirGuard::new("ok");
        let tensors = fixture_tensors();
        write_fixture(&tmp.0, &tensors, &manifest_value(&tensors));
        let file = load_loop_sidecar(&tmp.0, 8, 40).unwrap();
        assert_eq!(file.meta.format, "looped-mistral5-v1");
        assert_eq!(file.meta.core_start, 14);
        assert_eq!(file.meta.core_end, 30);
        assert_eq!(file.meta.mixer_blocks, vec![20]);
        assert_eq!(file.entry_a.len(), 128 * 8);
        assert_eq!(file.entry_b.len(), 8 * 128);
        assert_eq!(file.norm_s.len(), 3 * 8);
        assert_eq!(file.g_state.len(), 3 * 2);
        assert_eq!(file.mixers.len(), 1);
        assert_eq!(file.pass_lora.len(), 16);
        assert!(file.mixers[&20].0.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_bad_format() {
        let tmp = TempDirGuard::new("fmt");
        let tensors = fixture_tensors();
        let mut manifest = manifest_value(&tensors);
        manifest["format"] = serde_json::json!("looped-mistral5-v2");
        write_fixture(&tmp.0, &tensors, &manifest);
        assert!(load_loop_sidecar(&tmp.0, 8, 40)
            .unwrap_err()
            .to_string()
            .contains("format"));
    }

    #[test]
    fn rejects_core_end_above_num_blocks() {
        let tmp = TempDirGuard::new("coreend");
        let tensors = fixture_tensors();
        let mut manifest = manifest_value(&tensors);
        manifest["core_end"] = serde_json::json!(41);
        write_fixture(&tmp.0, &tensors, &manifest);
        assert!(load_loop_sidecar(&tmp.0, 8, 40)
            .unwrap_err()
            .to_string()
            .contains("core_end"));
    }

    #[test]
    fn rejects_mixer_block_outside_core() {
        let tmp = TempDirGuard::new("mixer");
        let tensors = fixture_tensors();
        let mut manifest = manifest_value(&tensors);
        manifest["mixer_blocks"] = serde_json::json!([10]);
        write_fixture(&tmp.0, &tensors, &manifest);
        assert!(load_loop_sidecar(&tmp.0, 8, 40)
            .unwrap_err()
            .to_string()
            .contains("mixer_blocks"));
    }

    #[test]
    fn rejects_bad_tensor_shape() {
        let tmp = TempDirGuard::new("shape");
        let mut tensors = fixture_tensors();
        tensors.insert("workspace_entry.a".into(), zeros(127, 8));
        // Digest is over bytes only, so recompute it for the mutated map.
        write_fixture(&tmp.0, &tensors, &manifest_value(&tensors));
        assert!(load_loop_sidecar(&tmp.0, 8, 40)
            .unwrap_err()
            .to_string()
            .contains("shape"));
    }

    #[test]
    fn rejects_bad_digest() {
        let tmp = TempDirGuard::new("digest");
        let tensors = fixture_tensors();
        let mut manifest = manifest_value(&tensors);
        manifest["digest"] = serde_json::json!("0x0000000000000000");
        write_fixture(&tmp.0, &tensors, &manifest);
        assert!(load_loop_sidecar(&tmp.0, 8, 40)
            .unwrap_err()
            .to_string()
            .contains("digest"));
    }
}
