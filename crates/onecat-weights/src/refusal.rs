// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral5 refusal-direction safetensors loader (R2).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::format::{FNV1A_64_BASIS, fnv1a_64_update};
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

/// Model identity recorded in a `cvec-v1` `adapter.json` manifest (docs §8.1).
#[derive(Debug, Clone, PartialEq)]
pub struct RefusalModel {
    pub family: String,
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub quant: String,
}

/// Parsed `adapter.json` manifest for a refusal adapter. Fields are the same
/// as the cvec manifest; `layers` is the raw `"FIRST:LAST"` string.
#[derive(Debug, Clone, PartialEq)]
pub struct RefusalManifest {
    pub format: String,
    pub kind: String,
    pub model: RefusalModel,
    pub digest: String,
    pub baked_scale: f32,
    pub layers: String,
}

/// A loaded refusal adapter. `dirs` is indexed by layer number and has length
/// `manifest.model.num_layers`; layers absent from the file are `None`.
/// Completeness for the manifest range is the caller's responsibility.
#[derive(Debug, Clone, PartialEq)]
pub struct RefusalFile {
    pub manifest: RefusalManifest,
    pub dirs: Vec<Option<Vec<f32>>>,
}

#[derive(Debug, Deserialize)]
struct RawRefusalModel {
    family: String,
    architecture: String,
    hidden_size: usize,
    num_layers: usize,
    quant: String,
}

#[derive(Debug, Deserialize)]
struct RawRefusalManifest {
    format: String,
    kind: String,
    model: RawRefusalModel,
    digest: String,
    baked_scale: f32,
    layers: String,
}

fn parse_manifest(raw_json: &str) -> Result<RefusalManifest> {
    let raw: RawRefusalManifest =
        serde_json::from_str(raw_json).context("failed to parse refusal adapter.json")?;
    if raw.format != "cvec-v1" {
        bail!("unsupported refusal format '{}' (expected 'cvec-v1')", raw.format);
    }
    if raw.kind != "activation" {
        bail!("unsupported refusal kind '{}' (expected 'activation')", raw.kind);
    }
    if raw.model.family != "mistral5" {
        bail!(
            "unsupported refusal model family '{}' (expected 'mistral5')",
            raw.model.family
        );
    }
    if raw.model.hidden_size == 0 {
        bail!("refusal manifest has hidden_size == 0");
    }
    if raw.model.num_layers == 0 {
        bail!("refusal manifest has num_layers == 0");
    }
    if !raw.baked_scale.is_finite() {
        bail!("refusal manifest has non-finite baked_scale {}", raw.baked_scale);
    }
    if raw.digest.trim().is_empty() {
        bail!("refusal manifest has empty digest");
    }
    parse_layers(&raw.layers)
        .with_context(|| format!("invalid refusal layers range '{}'", raw.layers))?;
    Ok(RefusalManifest {
        format: raw.format,
        kind: raw.kind,
        model: RefusalModel {
            family: raw.model.family,
            architecture: raw.model.architecture,
            hidden_size: raw.model.hidden_size,
            num_layers: raw.model.num_layers,
            quant: raw.model.quant,
        },
        digest: raw.digest,
        baked_scale: raw.baked_scale,
        layers: raw.layers,
    })
}

/// Parses a `"FIRST:LAST"` layer range, requiring `FIRST <= LAST`.
fn parse_layers(spec: &str) -> Result<(usize, usize)> {
    let (first, last) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("expected 'FIRST:LAST', got '{spec}'"))?;
    if first.is_empty() || last.is_empty() || last.contains(':') {
        bail!("expected 'FIRST:LAST', got '{spec}'");
    }
    let first: usize = first
        .parse()
        .with_context(|| format!("invalid first layer '{first}' in '{spec}'"))?;
    let last: usize = last
        .parse()
        .with_context(|| format!("invalid last layer '{last}' in '{spec}'"))?;
    if first > last {
        bail!("refusal layers range '{spec}' has first > last");
    }
    Ok((first, last))
}

/// Parses a manifest digest as a `u64`: hex (optionally `0x`-prefixed) or decimal.
fn parse_digest(text: &str) -> Result<u64> {
    let trimmed = text.trim();
    let hex = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X"));
    match hex {
        Some(hex) => u64::from_str_radix(hex, 16)
            .with_context(|| format!("invalid hex refusal digest '{text}'")),
        None if trimmed.bytes().any(|b| b.is_ascii_hexdigit() && !b.is_ascii_digit()) => {
            u64::from_str_radix(trimmed, 16)
                .with_context(|| format!("invalid hex refusal digest '{text}'"))
        }
        None => trimmed
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("invalid refusal digest '{text}'")),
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

/// Loads a refusal adapter: `adapter.json` in the same directory as the
/// `.safetensors` file given by `path`, whose tensors are FP32
/// `refusal.<layer>` vectors of shape `[hidden_size]`.
///
/// Verifies the manifest against `expected_hidden`/`expected_num_layers` and
/// the layer range, checks every tensor's dtype/shape/index, and recomputes
/// the digest as FNV-1a-64 over the raw tensor bytes in ascending name order,
/// followed by the little-endian `hidden_size` and `num_layers` (`u64`).
pub fn load_refusal_file(
    path: &Path,
    expected_hidden: usize,
    expected_num_layers: usize,
) -> Result<RefusalFile> {
    if expected_hidden == 0 || expected_num_layers == 0 {
        bail!(
            "invalid expected geometry hidden={expected_hidden} num_layers={expected_num_layers}"
        );
    }
    let dir = path.parent().ok_or_else(|| {
        anyhow::anyhow!("refusal path '{}' has no parent directory", path.display())
    })?;
    let manifest_path = dir.join("adapter.json");
    let raw_json = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read refusal manifest '{}'", manifest_path.display()))?;
    let manifest = parse_manifest(&raw_json)?;
    if manifest.model.hidden_size != expected_hidden {
        bail!(
            "refusal manifest hidden_size {} != expected {expected_hidden}",
            manifest.model.hidden_size
        );
    }
    if manifest.model.num_layers != expected_num_layers {
        bail!(
            "refusal manifest num_layers {} != expected {expected_num_layers}",
            manifest.model.num_layers
        );
    }
    let (layers_first, layers_last) = parse_layers(&manifest.layers)?;
    if layers_last >= expected_num_layers {
        bail!(
            "refusal layers range '{}' exceeds num_layers {expected_num_layers}",
            manifest.layers
        );
    }

    let source = SafetensorsSource::open(path)?;
    let num_layers = manifest.model.num_layers;
    let hidden = manifest.model.hidden_size;
    let mut dirs: Vec<Option<Vec<f32>>> = vec![None; num_layers];

    let mut names: Vec<&str> = source.tensor_names();
    names.sort_unstable();
    let mut any_tensor = false;
    let mut digest_state = FNV1A_64_BASIS;
    for name in names {
        let layer_text = name.strip_prefix("refusal.").ok_or_else(|| {
            anyhow::anyhow!("unexpected refusal tensor '{name}' (expected refusal.<layer>)")
        })?;
        let layer: usize = layer_text
            .parse()
            .with_context(|| format!("invalid layer index in refusal tensor '{name}'"))?;
        if layer < layers_first || layer > layers_last {
            bail!(
                "refusal tensor '{name}' layer {layer} outside manifest range {layers_first}:{layers_last}"
            );
        }
        if layer >= num_layers {
            bail!("refusal tensor '{name}' layer {layer} >= num_layers {num_layers}");
        }
        let meta = source
            .meta(name)
            .ok_or_else(|| anyhow::anyhow!("refusal tensor '{name}' missing from header"))?;
        if meta.dtype != SourceDtype::F32 {
            bail!("refusal tensor '{name}' has dtype {:?} (expected F32)", meta.dtype);
        }
        if meta.shape != [hidden] {
            bail!("refusal tensor '{name}' has shape {:?} (expected [{hidden}])", meta.shape);
        }
        let expected_byte_len = hidden.checked_mul(4).ok_or_else(|| {
            anyhow::anyhow!("hidden_size {hidden} overflows FP32 byte length")
        })?;
        if meta.byte_len != expected_byte_len {
            bail!(
                "refusal tensor '{name}' byte_len {} != {expected_byte_len} for FP32 [{hidden}]",
                meta.byte_len
            );
        }
        let bytes = source.read_tensor_vec(name)?;
        if bytes.len() != meta.byte_len {
            bail!(
                "refusal tensor '{name}' read {} bytes, expected {}",
                bytes.len(),
                meta.byte_len
            );
        }
        digest_state = fnv1a_64_update(digest_state, &bytes);
        let values = decode_fp32_le(name, &bytes)?;
        if dirs[layer].is_some() {
            bail!("duplicate refusal tensor '{name}'");
        }
        dirs[layer] = Some(values);
        any_tensor = true;
    }
    if !any_tensor {
        bail!(
            "refusal safetensors '{}' contains no refusal tensors",
            path.display()
        );
    }
    digest_state = fnv1a_64_update(digest_state, &u64::try_from(hidden)?.to_le_bytes());
    digest_state = fnv1a_64_update(digest_state, &u64::try_from(num_layers)?.to_le_bytes());
    let expected_digest = parse_digest(&manifest.digest)?;
    if digest_state != expected_digest {
        bail!(
            "refusal digest mismatch: computed {:#018x}, manifest '{}'",
            digest_state,
            manifest.digest
        );
    }

    Ok(RefusalFile { manifest, dirs })
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("onecat_refusal_{tag}_{}_{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn compute_digest(tensors: &[(&str, Vec<f32>)], hidden: usize, num_layers: usize) -> u64 {
        let mut sorted: Vec<(&str, &Vec<f32>)> =
            tensors.iter().map(|(n, v)| (*n, v)).collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let mut state = FNV1A_64_BASIS;
        for (_, values) in sorted {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            state = fnv1a_64_update(state, &bytes);
        }
        state = fnv1a_64_update(state, &u64::try_from(hidden).unwrap().to_le_bytes());
        state = fnv1a_64_update(state, &u64::try_from(num_layers).unwrap().to_le_bytes());
        state
    }

    fn write_st(
        path: &Path,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) {
        let mut hdr = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()] }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    /// Writes a synthetic refusal file + `adapter.json` for `hidden` x `num_layers`.
    /// `layers` controls which `refusal.<layer>` tensors are present; geometry/digest
    /// overrides let a test break exactly one invariant.
    fn fixture(
        dir: &Path,
        hidden: usize,
        num_layers: usize,
        layers: &[usize],
        manifest_layers: &str,
        digest_override: Option<&str>,
        shape_override: Option<usize>,
    ) -> PathBuf {
        let count = shape_override.unwrap_or(hidden);
        let tensors: Vec<(&str, Vec<f32>)> = layers
            .iter()
            .map(|&l| {
                (
                    Box::leak(format!("refusal.{l}").into_boxed_str()) as &str,
                    (0..count)
                        .map(|i| (l as f32) * 10.0 + i as f32)
                        .collect::<Vec<f32>>(),
                )
            })
            .collect();
        let digest = match digest_override {
            Some(d) => d.to_string(),
            None => format!("{:#018x}", compute_digest(&tensors, hidden, num_layers)),
        };
        let manifest = serde_json::json!({
            "format": "cvec-v1",
            "kind": "activation",
            "model": {
                "family": "mistral5",
                "architecture": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "hidden_size": hidden,
                "num_layers": num_layers,
                "quant": "mxfp4"
            },
            "digest": digest,
            "baked_scale": 1.0,
            "layers": manifest_layers
        });
        std::fs::write(dir.join("adapter.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
        let st_tensors: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
            .iter()
            .map(|(name, values)| {
                let shape_val = shape_override.unwrap_or(hidden);
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let shape: &[usize] = &*Box::leak(Box::new([shape_val]) as Box<[usize]>);
                (*name, "F32", shape, bytes)
            })
            .collect();
        let refs: Vec<(&str, &str, &[usize], &[u8])> = st_tensors
            .iter()
            .map(|(n, d, s, b)| (*n, *d, *s, &b[..]))
            .collect();
        let path = dir.join("refusal.safetensors");
        write_st(&path, &refs);
        path
    }

    #[test]
    fn loads_valid_file() {
        let tmp = TempDir::new("ok");
        let path = fixture(&tmp.0, 8, 4, &[0, 1, 2, 3], "0:3", None, None);
        let file = load_refusal_file(&path, 8, 4).unwrap();
        assert_eq!(file.manifest.layers, "0:3");
        assert_eq!(file.manifest.model.hidden_size, 8);
        assert_eq!(file.dirs.len(), 4);
        assert_eq!(
            file.dirs[2].as_ref().unwrap(),
            &(0..8).map(|i| 20.0 + i as f32).collect::<Vec<f32>>()
        );
    }

    #[test]
    fn rejects_bad_digest() {
        let tmp = TempDir::new("digest");
        let path = fixture(&tmp.0, 8, 4, &[0, 1, 2, 3], "0:3", Some("0x0000000000000001"), None);
        let err = load_refusal_file(&path, 8, 4).unwrap_err().to_string();
        assert!(err.contains("digest mismatch"), "{err}");
    }

    #[test]
    fn rejects_bad_geometry() {
        let tmp = TempDir::new("geometry");
        // Tensor shape [4] while hidden_size is 8.
        let path = fixture(&tmp.0, 8, 4, &[0, 1], "0:1", None, Some(4));
        let err = load_refusal_file(&path, 8, 4).unwrap_err().to_string();
        assert!(err.contains("shape"), "{err}");
        // Expected geometry mismatch against the manifest.
        let path = fixture(&tmp.0, 8, 4, &[0, 1, 2, 3], "0:3", None, None);
        assert!(load_refusal_file(&path, 16, 4).is_err());
        assert!(load_refusal_file(&path, 8, 2).is_err());
    }

    #[test]
    fn rejects_out_of_range_layer() {
        let tmp = TempDir::new("range");
        // Tensor layer 3 but the manifest only covers 0:1.
        let path = fixture(&tmp.0, 8, 4, &[0, 3], "0:1", None, None);
        let err = load_refusal_file(&path, 8, 4).unwrap_err().to_string();
        assert!(err.contains("outside manifest range"), "{err}");
        // Manifest range exceeding num_layers.
        let path = fixture(&tmp.0, 8, 4, &[0, 1], "0:9", None, None);
        assert!(load_refusal_file(&path, 8, 4).is_err());
    }

    #[test]
    fn parse_helpers() {
        assert_eq!(parse_layers("0:3").unwrap(), (0, 3));
        assert!(parse_layers("3:0").is_err());
        assert_eq!(parse_digest("0x0123456789abcdef").unwrap(), 0x0123456789abcdef);
        assert_eq!(parse_digest("42").unwrap(), 42);
    }
}
