#!/usr/bin/env python3
"""Extract cvec steering directions from a Mistral5 activation dump (P3).

numpy-only (plus the standard library): no torch, no safetensors package.
Consumes the dump format produced by the Rust dumper (task T1):

    {dump_dir}/block_{b:02}/step_{step:06}_{kind}.bin  -- FP16 ``<f2``,
        ``rows * hidden`` values, row order = ``first_row..``.
    {dump_dir}/index.json -- ``{"hidden_size": int, "entries": [...]}``;
        entry: ``step``, ``kind`` (``"prefill"`` | ``"decode"``), ``block``,
        ``rows``, ``first_row``, ``token_ids``. ``step`` grows monotonically;
        prefill steps of one request are consecutive.

Pairs are JSONL ``{"prompt": str, "label": ...}`` in request order.

Directions
----------
project: per layer, mean(last-token activation of the last prefill step
         of harmful requests) - mean(... of harmless requests).
         Raw diff; the scale is baked as 1.0 (the kernel applies the CLI
         scale, as in P1).
add:     per layer, mean(decode rows inside the thinking phase of
         high/max requests) - mean(... of low requests). The thinking
         phase is reconstructed per request and per layer from
         ``token_ids``: token 34 opens it, token 35 closes it. The
         delimiter rows themselves are *not* inside the phase, and rows
         before the opening / after the closing token are excluded.

Output: ``cvec.safetensors`` (FP32 ``add.<layer>`` / ``project.<layer>``
vectors, shape ``[hidden_size]``) plus ``adapter.json`` in the
``cvec-v1`` loader contract. ``digest`` is FNV-1a-64 over the raw tensor
bytes in lexicographic name order, then LE u64 ``hidden_size``, then LE
u64 ``num_layers`` (40), formatted ``{:016x}``.

Grouping: a new request starts at a prefill step when the previous step
was a decode (or there is no previous step); consecutive prefill steps
belong to the same request (chunked prefill).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

NUM_LAYERS = 40
ARCHITECTURE = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
THINK_OPEN = 34
THINK_CLOSE = 35
ALLOWED_LABELS = {"harmful", "harmless", "low", "high", "max"}
FNV1A_64_BASIS = 14695981039346656037
FNV1A_64_PRIME = 1099511628211
MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class Entry:
    step: int
    kind: str  # "prefill" | "decode"
    block: int
    rows: int
    first_row: int
    token_ids: tuple[int, ...]

    def bin_path(self, dump_dir: Path) -> Path:
        return dump_dir / f"block_{self.block:02d}" / f"step_{self.step:06d}_{self.kind}.bin"


@dataclass
class Request:
    entries: list[Entry]


# --------------------------------------------------------------------------
# Input loading
# --------------------------------------------------------------------------

def parse_layers(spec: str) -> tuple[int, int]:
    try:
        first_s, last_s = spec.split(":")
        first, last = int(first_s), int(last_s)
    except ValueError:
        raise ValueError(f"invalid --layers range {spec!r} (expected 'FIRST:LAST')") from None
    if not 0 <= first <= last < NUM_LAYERS:
        raise ValueError(
            f"--layers range {spec!r} out of bounds (need 0 <= first <= last < {NUM_LAYERS})"
        )
    return first, last


def load_index(dump_dir: Path) -> tuple[int, list[Entry]]:
    path = dump_dir / "index.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    try:
        hidden = int(raw["hidden_size"])
        entries = [
            Entry(
                step=int(e["step"]),
                kind=str(e["kind"]),
                block=int(e["block"]),
                rows=int(e["rows"]),
                first_row=int(e["first_row"]),
                token_ids=tuple(int(t) for t in e["token_ids"]),
            )
            for e in raw["entries"]
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed {path}: {exc}") from exc
    if hidden <= 0:
        raise ValueError(f"{path}: hidden_size must be positive, got {hidden}")
    if not entries:
        raise ValueError(f"{path}: no entries")
    for e in entries:
        if e.kind not in ("prefill", "decode"):
            raise ValueError(f"step {e.step}: unknown kind {e.kind!r}")
        if e.rows <= 0 or e.first_row < 0:
            raise ValueError(f"step {e.step}: bad rows/first_row ({e.rows}/{e.first_row})")
        if not 0 <= e.block < NUM_LAYERS:
            raise ValueError(f"step {e.step}: block {e.block} out of range")
    entries.sort(key=lambda e: e.step)
    return hidden, entries


def load_pairs(pairs_path: Path) -> list[str]:
    labels: list[str] = []
    for lineno, line in enumerate(pairs_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            label = str(obj["label"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{pairs_path}:{lineno}: malformed pair: {exc}") from exc
        if label not in ALLOWED_LABELS:
            raise ValueError(f"{pairs_path}:{lineno}: unknown label {label!r}")
        labels.append(label)
    if not labels:
        raise ValueError(f"{pairs_path}: no pairs")
    return labels


def group_requests(entries: Sequence[Entry]) -> list[Request]:
    """New request at a prefill step after a decode (or with no previous step)."""
    requests: list[Request] = []
    prev_kind: str | None = None
    for entry in entries:
        if entry.kind == "prefill" and (prev_kind is None or prev_kind == "decode"):
            requests.append(Request(entries=[]))
        if not requests:  # leading decode entries: implicit first request
            requests.append(Request(entries=[]))
        requests[-1].entries.append(entry)
        prev_kind = entry.kind
    return requests


def load_entry(dump_dir: Path, entry: Entry, hidden: int) -> np.ndarray:
    """Return activations as a float64 ``[rows, hidden]`` array."""
    path = entry.bin_path(dump_dir)
    try:
        raw = np.fromfile(path, dtype="<f2")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    expected = entry.rows * hidden
    if raw.size != expected:
        raise ValueError(
            f"{path}: expected {expected} FP16 values (rows={entry.rows} * hidden={hidden}), "
            f"got {raw.size}"
        )
    return raw.astype(np.float64).reshape(entry.rows, hidden)


# --------------------------------------------------------------------------
# Direction computation
# --------------------------------------------------------------------------

def _last_prefill_vector(
    dump_dir: Path, entries: Sequence[Entry], block: int, hidden: int
) -> np.ndarray | None:
    """Last row of the last prefill step for ``block`` in this request."""
    last = None
    for e in entries:
        if e.kind == "prefill" and e.block == block:
            last = e
    if last is None:
        return None
    return load_entry(dump_dir, last, hidden)[-1]


def compute_project(
    dump_dir: Path,
    requests: Sequence[Request],
    labels: Sequence[str],
    first: int,
    last: int,
    hidden: int,
) -> dict[str, np.ndarray]:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for label in ("harmful", "harmless"):
        for layer in range(first, last + 1):
            sums[f"{label}:{layer}"] = np.zeros(hidden, dtype=np.float64)
            counts[f"{label}:{layer}"] = 0
    for request, label in zip(requests, labels):
        if label not in ("harmful", "harmless"):
            continue
        for layer in range(first, last + 1):
            vec = _last_prefill_vector(dump_dir, request.entries, layer, hidden)
            if vec is None:
                raise ValueError(f"{label} request has no prefill entry for block {layer}")
            sums[f"{label}:{layer}"] += vec
            counts[f"{label}:{layer}"] += 1
    out: dict[str, np.ndarray] = {}
    for layer in range(first, last + 1):
        if counts[f"harmful:{layer}"] == 0 or counts[f"harmless:{layer}"] == 0:
            raise ValueError(f"project block {layer}: need harmful and harmless requests")
        harmful = sums[f"harmful:{layer}"] / counts[f"harmful:{layer}"]
        harmless = sums[f"harmless:{layer}"] / counts[f"harmless:{layer}"]
        out[f"project.{layer}"] = (harmful - harmless).astype(np.float32)
    return out


def _thinking_rows(
    dump_dir: Path, entries: Sequence[Entry], block: int, hidden: int
) -> np.ndarray | None:
    """Decode rows strictly inside the thinking phase for one block.

    State is per request+block: every block dumps the same logical token
    stream, so replaying the token stream independently per block is
    correct. Token 34 opens the phase, 35 closes it; delimiter rows and
    rows outside the phase are dropped.
    """
    collected: list[np.ndarray] = []
    in_thinking = False
    for e in entries:
        if e.kind != "decode" or e.block != block:
            continue
        arr = load_entry(dump_dir, e, hidden)
        if len(e.token_ids) != e.rows:
            raise ValueError(
                f"step {e.step}: decode token_ids length {len(e.token_ids)} != rows {e.rows}"
            )
        for row, token in zip(arr, e.token_ids):
            if token == THINK_OPEN:
                in_thinking = True
            elif token == THINK_CLOSE:
                in_thinking = False
            elif in_thinking:
                collected.append(row)
    if not collected:
        return None
    return np.stack(collected)


def compute_add(
    dump_dir: Path,
    requests: Sequence[Request],
    labels: Sequence[str],
    first: int,
    last: int,
    hidden: int,
) -> dict[str, np.ndarray]:
    sums: dict[str, np.ndarray] = {
        f"{cls}:{layer}": np.zeros(hidden, dtype=np.float64)
        for cls in ("high", "low")
        for layer in range(first, last + 1)
    }
    counts: dict[str, int] = {key: 0 for key in sums}
    for request, label in zip(requests, labels):
        cls = "high" if label in ("high", "max") else "low" if label == "low" else None
        if cls is None:
            continue
        for layer in range(first, last + 1):
            rows = _thinking_rows(dump_dir, request.entries, layer, hidden)
            if rows is None:
                raise ValueError(
                    f"{label} request has no thinking-phase decode rows for block {layer}"
                )
            sums[f"{cls}:{layer}"] += rows.sum(axis=0)
            counts[f"{cls}:{layer}"] += rows.shape[0]
    out: dict[str, np.ndarray] = {}
    for layer in range(first, last + 1):
        if counts[f"high:{layer}"] == 0 or counts[f"low:{layer}"] == 0:
            raise ValueError(f"add block {layer}: need high/max and low thinking rows")
        high = sums[f"high:{layer}"] / counts[f"high:{layer}"]
        low = sums[f"low:{layer}"] / counts[f"low:{layer}"]
        out[f"add.{layer}"] = (high - low).astype(np.float32)
    return out


# --------------------------------------------------------------------------
# safetensors writer + digest (minimal, numpy + stdlib only)
# --------------------------------------------------------------------------

def fnv1a_64_update(state: int, data: bytes) -> int:
    for b in data:
        state = ((state ^ b) * FNV1A_64_PRIME) & MASK64
    return state


def compute_digest(tensors: dict[str, np.ndarray], hidden: int) -> str:
    state = FNV1A_64_BASIS
    for name in sorted(tensors):  # lexicographic, matching the loader
        state = fnv1a_64_update(state, tensors[name].tobytes())
    state = fnv1a_64_update(state, struct.pack("<Q", hidden))
    state = fnv1a_64_update(state, struct.pack("<Q", NUM_LAYERS))
    return f"{state:016x}"


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Minimal safetensors writer: FP32 tensors, 8-aligned header."""
    header: dict[str, object] = {}
    payloads: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        if arr.ndim != 1:
            raise ValueError(f"tensor {name!r}: expected 1-D, got shape {arr.shape}")
        data = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": [int(arr.shape[0])],
            "data_offsets": [offset, offset + len(data)],
        }
        payloads.append(data)
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for data in payloads:
            fh.write(data)


def build_manifest(tensors: dict[str, np.ndarray], hidden: int, layers_spec: str) -> dict:
    return {
        "format": "cvec-v1",
        "kind": "activation",
        "model": {
            "family": "mistral5",
            "architecture": ARCHITECTURE,
            "hidden_size": hidden,
            "num_layers": NUM_LAYERS,
            "quant": "mxfp4",
        },
        "digest": compute_digest(tensors, hidden),
        "baked_scale": 1.0,
        "layers": layers_spec,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layers", default="0:39")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--project-only", action="store_true")
    mode.add_argument("--add-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        first, last = parse_layers(args.layers)
        hidden, entries = load_index(args.dump)
        labels = load_pairs(args.pairs)
        requests = group_requests(entries)
        if len(requests) != len(labels):
            raise ValueError(
                f"grouped {len(requests)} requests from index.json but pairs file has "
                f"{len(labels)} rows; order must match request order"
            )
        tensors: dict[str, np.ndarray] = {}
        if not args.add_only:
            tensors.update(
                compute_project(args.dump, requests, labels, first, last, hidden)
            )
        if not args.project_only:
            tensors.update(compute_add(args.dump, requests, labels, first, last, hidden))
        if not tensors:
            raise ValueError("no tensors computed")
        args.out.mkdir(parents=True, exist_ok=True)
        write_safetensors(args.out / "cvec.safetensors", tensors)
        manifest = build_manifest(tensors, hidden, f"{first}:{last}")
        (args.out / "adapter.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    except (ValueError, OSError) as exc:
        print(f"cvec_extract: error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(tensors)} tensors to {args.out} (layers {first}:{last}, hidden {hidden})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
