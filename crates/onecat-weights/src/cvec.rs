// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Mistral5 cvec (activation steering) safetensors loader.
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
pub struct CvecModel {
    pub family: String,
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub quant: String,
}

/// Parsed `adapter.json` manifest for a `cvec-v1` activation adapter.
///
/// Unknown fields are ignored. `layers` is the raw `"FIRST:LAST"` string; it is
/// parsed and validated by [`load_cvec_file`]. `baked_scale` is informational
/// only and is not applied by the loader.
#[derive(Debug, Clone, PartialEq)]
pub struct CvecManifest {
    pub format: String,
    pub kind: String,
    pub model: CvecModel,
    pub digest: String,
    pub baked_scale: f32,
    pub layers: String,
}

/// A loaded cvec adapter. `add`/`project` are indexed by layer number and have
/// length `manifest.model.num_layers`; layers absent from the file are `None`.
/// Completeness for the active modes is the caller's responsibility.
#[derive(Debug, Clone, PartialEq)]
pub struct CvecFile {
    pub manifest: CvecManifest,
    pub add: Vec<Option<Vec<f32>>>,
    pub project: Vec<Option<Vec<f32>>>,
}

#[derive(Debug, Deserialize)]
struct RawCvecModel {
    family: String,
    architecture: String,
    hidden_size: usize,
    num_layers: usize,
    quant: String,
}

#[derive(Debug, Deserialize)]
struct RawCvecManifest {
    format: String,
    kind: String,
    model: RawCvecModel,
    digest: String,
    baked_scale: f32,
    layers: String,
}

fn parse_manifest(raw_json: &str) -> Result<CvecManifest> {
    let raw: RawCvecManifest =
        serde_json::from_str(raw_json).context("failed to parse cvec adapter.json")?;
    if raw.format != "cvec-v1" {
        bail!("unsupported cvec format '{}' (expected 'cvec-v1')", raw.format);
    }
    if raw.kind != "activation" {
        bail!("unsupported cvec kind '{}' (expected 'activation')", raw.kind);
    }
    if raw.model.family != "mistral5" {
        bail!(
            "unsupported cvec model family '{}' (expected 'mistral5')",
            raw.model.family
        );
    }
    if raw.model.hidden_size == 0 {
        bail!("cvec manifest has hidden_size == 0");
    }
    if raw.model.num_layers == 0 {
        bail!("cvec manifest has num_layers == 0");
    }
    if !raw.baked_scale.is_finite() {
        bail!("cvec manifest has non-finite baked_scale {}", raw.baked_scale);
    }
    if raw.digest.trim().is_empty() {
        bail!("cvec manifest has empty digest");
    }
    // Validate the layer range now (the loader re-checks it against the
    // expected geometry) so a malformed manifest fails before any tensor I/O.
    parse_layers(&raw.layers)
        .with_context(|| format!("invalid cvec layers range '{}'", raw.layers))?;
    Ok(CvecManifest {
        format: raw.format,
        kind: raw.kind,
        model: CvecModel {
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
        bail!("cvec layers range '{spec}' has first > last");
    }
    Ok((first, last))
}

/// Parses a manifest digest as a `u64`: hex (optionally `0x`-prefixed) or
/// decimal. Producers are not required to pick one encoding; the computed
/// FNV-1a-64 value is what matters.
fn parse_digest(text: &str) -> Result<u64> {
    let trimmed = text.trim();
    let hex = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X"));
    match hex {
        Some(hex) => u64::from_str_radix(hex, 16)
            .with_context(|| format!("invalid hex cvec digest '{text}'")),
        // Bare hex (contains a-f) vs decimal: a decimal string has no letters.
        None if trimmed.bytes().any(|b| b.is_ascii_hexdigit() && !b.is_ascii_digit()) => {
            u64::from_str_radix(trimmed, 16)
                .with_context(|| format!("invalid hex cvec digest '{text}'"))
        }
        None => trimmed
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("invalid cvec digest '{text}'")),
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

/// Loads a cvec adapter: `adapter.json` in the same directory as the
/// `.safetensors` file given by `path`, whose tensors are FP32
/// `add.<layer>` / `project.<layer>` vectors of shape `[hidden_size]`.
///
/// Verifies the manifest against `expected_hidden`/`expected_num_layers` and
/// the layer range, checks every tensor's dtype/shape/index, and recomputes
/// the digest as FNV-1a-64 over the raw tensor bytes in ascending name order,
/// followed by the little-endian `hidden_size` and `num_layers` (`u64`).
pub fn load_cvec_file(
    path: &Path,
    expected_hidden: usize,
    expected_num_layers: usize,
) -> Result<CvecFile> {
    if expected_hidden == 0 || expected_num_layers == 0 {
        bail!(
            "invalid expected geometry hidden={expected_hidden} num_layers={expected_num_layers}"
        );
    }
    let dir = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("cvec path '{}' has no parent directory", path.display()))?;
    let manifest_path = dir.join("adapter.json");
    let raw_json = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read cvec manifest '{}'", manifest_path.display()))?;
    let manifest = parse_manifest(&raw_json)?;
    if manifest.model.hidden_size != expected_hidden {
        bail!(
            "cvec manifest hidden_size {} != expected {expected_hidden}",
            manifest.model.hidden_size
        );
    }
    if manifest.model.num_layers != expected_num_layers {
        bail!(
            "cvec manifest num_layers {} != expected {expected_num_layers}",
            manifest.model.num_layers
        );
    }
    let (layers_first, layers_last) = parse_layers(&manifest.layers)?;
    if layers_last >= expected_num_layers {
        bail!(
            "cvec layers range '{}' exceeds num_layers {expected_num_layers}",
            manifest.layers
        );
    }

    let source = SafetensorsSource::open(path)?;
    let num_layers = manifest.model.num_layers;
    let hidden = manifest.model.hidden_size;
    let mut add: Vec<Option<Vec<f32>>> = vec![None; num_layers];
    let mut project: Vec<Option<Vec<f32>>> = vec![None; num_layers];

    // Header metadata gives dtype/shape/byte_len without reading tensor data;
    // raw bytes are fetched once via `read_tensor_vec` for hashing + decoding.
    let mut names: Vec<&str> = source.tensor_names();
    names.sort_unstable();
    let mut any_tensor = false;
    let mut digest_state = FNV1A_64_BASIS;
    for name in names {
        let (kind, layer_text) = if let Some(rest) = name.strip_prefix("add.") {
            ("add", rest)
        } else if let Some(rest) = name.strip_prefix("project.") {
            ("project", rest)
        } else {
            bail!("unexpected cvec tensor '{name}' (expected add.<layer> or project.<layer>)");
        };
        let layer: usize = layer_text
            .parse()
            .with_context(|| format!("invalid layer index in cvec tensor '{name}'"))?;
        if layer < layers_first || layer > layers_last {
            bail!(
                "cvec tensor '{name}' layer {layer} outside manifest range {layers_first}:{layers_last}"
            );
        }
        if layer >= num_layers {
            bail!("cvec tensor '{name}' layer {layer} >= num_layers {num_layers}");
        }
        let meta = source
            .meta(name)
            .ok_or_else(|| anyhow::anyhow!("cvec tensor '{name}' missing from header"))?;
        if meta.dtype != SourceDtype::F32 {
            bail!("cvec tensor '{name}' has dtype {:?} (expected F32)", meta.dtype);
        }
        if meta.shape != [hidden] {
            bail!("cvec tensor '{name}' has shape {:?} (expected [{hidden}])", meta.shape);
        }
        let expected_byte_len = hidden.checked_mul(4).ok_or_else(|| {
            anyhow::anyhow!("hidden_size {hidden} overflows FP32 byte length")
        })?;
        if meta.byte_len != expected_byte_len {
            bail!(
                "cvec tensor '{name}' byte_len {} != {expected_byte_len} for FP32 [{hidden}]",
                meta.byte_len
            );
        }
        let bytes = source.read_tensor_vec(name)?;
        if bytes.len() != meta.byte_len {
            bail!(
                "cvec tensor '{name}' read {} bytes, expected {}",
                bytes.len(),
                meta.byte_len
            );
        }
        digest_state = fnv1a_64_update(digest_state, &bytes);
        let values = decode_fp32_le(name, &bytes)?;
        let slot = if kind == "add" {
            &mut add[layer]
        } else {
            &mut project[layer]
        };
        if slot.is_some() {
            bail!("duplicate cvec tensor '{name}'");
        }
        *slot = Some(values);
        any_tensor = true;
    }
    if !any_tensor {
        bail!("cvec safetensors '{}' contains no add/project tensors", path.display());
    }
    digest_state = fnv1a_64_update(digest_state, &u64::try_from(hidden)?.to_le_bytes());
    digest_state = fnv1a_64_update(digest_state, &u64::try_from(num_layers)?.to_le_bytes());
    let expected_digest = parse_digest(&manifest.digest)?;
    if digest_state != expected_digest {
        bail!(
            "cvec digest mismatch: computed {:#018x}, manifest '{}'",
            digest_state,
            manifest.digest
        );
    }

    Ok(CvecFile {
        manifest,
        add,
        project,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_manifest_json() -> String {
        serde_json::json!({
            "format": "cvec-v1",
            "kind": "activation",
            "model": {
                "family": "mistral5",
                "architecture": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "hidden_size": 8,
                "num_layers": 4,
                "quant": "mxfp4"
            },
            "digest": "0x0000000000000000",
            "baked_scale": 1.0,
            "layers": "0:3",
            "unknown_future_field": true
        })
        .to_string()
    }

    #[test]
    fn parse_manifest_accepts_valid_and_ignores_unknown_fields() {
        let manifest = parse_manifest(&valid_manifest_json()).unwrap();
        assert_eq!(manifest.format, "cvec-v1");
        assert_eq!(manifest.kind, "activation");
        assert_eq!(manifest.model.family, "mistral5");
        assert_eq!(manifest.model.hidden_size, 8);
        assert_eq!(manifest.model.num_layers, 4);
        assert_eq!(manifest.layers, "0:3");
        assert_eq!(manifest.baked_scale, 1.0);
    }

    #[test]
    fn parse_manifest_rejects_wrong_format_kind_and_family() {
        let mut value: serde_json::Value =
            serde_json::from_str(&valid_manifest_json()).unwrap();
        value["format"] = serde_json::json!("cvec-v2");
        assert!(parse_manifest(&value.to_string()).is_err());

        let mut value: serde_json::Value =
            serde_json::from_str(&valid_manifest_json()).unwrap();
        value["kind"] = serde_json::json!("weights");
        assert!(parse_manifest(&value.to_string()).is_err());

        let mut value: serde_json::Value =
            serde_json::from_str(&valid_manifest_json()).unwrap();
        value["model"]["family"] = serde_json::json!("other");
        assert!(parse_manifest(&value.to_string()).is_err());
    }

    #[test]
    fn parse_layers_requires_first_le_last() {
        assert_eq!(parse_layers("0:3").unwrap(), (0, 3));
        assert_eq!(parse_layers("2:2").unwrap(), (2, 2));
        assert!(parse_layers("3:2").is_err());
        assert!(parse_layers("3").is_err());
        assert!(parse_layers("0:3:4").is_err());
        assert!(parse_layers(":3").is_err());
        assert!(parse_layers("a:b").is_err());
    }

    #[test]
    fn parse_digest_accepts_hex_and_decimal() {
        assert_eq!(parse_digest("0x0123456789abcdef").unwrap(), 0x0123456789abcdef);
        assert_eq!(parse_digest("0123456789abcdef").unwrap(), 0x0123456789abcdef);
        assert_eq!(parse_digest("42").unwrap(), 42);
        assert!(parse_digest("not-a-digest").is_err());
    }

    #[test]
    fn decode_fp32_le_round_trips() {
        let values = [1.0f32, -2.5, 0.0, 3.25];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode_fp32_le("t", &bytes).unwrap(), values.to_vec());
        assert!(decode_fp32_le("t", &[0u8; 3]).is_err());
    }
}
