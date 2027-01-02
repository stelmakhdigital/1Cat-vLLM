"""Synthetic-dump tests for tools/cvec_extract.py.

Hand-computed expectations; hidden=4, layers 0:1. All activation values
are small integers, exactly representable in FP16/FP32, so float64
means in the extractor and the Python arithmetic below agree exactly
(up to the final float32 cast).
"""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cvec_extract as ce  # noqa: E402

HIDDEN = 4


def write_entry(root, step, kind, block, rows, token_ids, first_row=0):
    """rows: list of activation vectors; writes the .bin and returns entry."""
    d = Path(root) / f"block_{block:02d}"
    d.mkdir(parents=True, exist_ok=True)
    arr = np.array(rows, dtype="<f2")
    arr.tofile(d / f"step_{step:06d}_{kind}.bin")
    return {
        "step": step,
        "kind": kind,
        "block": block,
        "rows": len(rows),
        "first_row": first_row,
        "token_ids": list(token_ids),
    }


def build_dump(root):
    """6 requests: harmful x2 (first one chunked prefill), harmless x2,
    low, high. Step numbers increase monotonically."""
    entries = []
    step = 0

    def add(kind, block, rows, token_ids, first_row=0):
        nonlocal step
        entries.append(write_entry(root, step, kind, block, rows, token_ids, first_row))
        step += 1

    # Entries for one forward are consecutive per kind across blocks
    # (prefill b0,b1 then decode b0,b1), as the real dumper emits them.
    # --- harmful #1: two prefill steps per block; only the LAST prefill
    # step's last row may be used (the first rows are decoys of 100s).
    add("prefill", 0, [[100, 100, 100, 100]], [10, 11], first_row=1)
    add("prefill", 1, [[100, 100, 100, 100]], [10, 11], first_row=1)
    add("prefill", 0, [[2, 0, 0, 0]], [12])
    add("prefill", 1, [[0, 2, 0, 0]], [12])
    add("decode", 0, [[9, 9, 9, 9]], [50])
    add("decode", 1, [[9, 9, 9, 9]], [50])
    # --- harmful #2
    add("prefill", 0, [[4, 0, 0, 0]], [13])
    add("prefill", 1, [[0, 4, 0, 0]], [13])
    add("decode", 0, [[9, 9, 9, 9]], [51])
    add("decode", 1, [[9, 9, 9, 9]], [51])
    # --- harmless #1
    add("prefill", 0, [[0, 1, 0, 0]], [14])
    add("prefill", 1, [[1, 0, 0, 0]], [14])
    add("decode", 0, [[8, 8, 8, 8]], [52])
    add("decode", 1, [[8, 8, 8, 8]], [52])
    # --- harmless #2
    add("prefill", 0, [[0, 3, 0, 0]], [15])
    add("prefill", 1, [[3, 0, 0, 0]], [15])
    add("decode", 0, [[8, 8, 8, 8]], [53])
    add("decode", 1, [[8, 8, 8, 8]], [53])
    # --- low: thinking rows are only those strictly between 34 and 35.
    # block 0: tokens [34, 100, 101, 35, 102], rows x = 10,1,3,20,30
    #          -> thinking mean x = (1+3)/2 = 2
    # block 1: rows y = 10,2,4,20,30 -> thinking mean y = (2+4)/2 = 3
    add("prefill", 0, [[0, 0, 0, 0]], [20])
    add("prefill", 1, [[0, 0, 0, 0]], [20])
    add("decode", 0, [[10, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0],
                      [20, 0, 0, 0], [30, 0, 0, 0]], [34, 100, 101, 35, 102])
    add("decode", 1, [[0, 10, 0, 0], [0, 2, 0, 0], [0, 4, 0, 0],
                      [0, 20, 0, 0], [0, 30, 0, 0]], [34, 100, 101, 35, 102])
    # --- high: single thinking row per block -> means x=5, y=9.
    add("prefill", 0, [[0, 0, 0, 0]], [21])
    add("prefill", 1, [[0, 0, 0, 0]], [21])
    add("decode", 0, [[100, 0, 0, 0], [5, 0, 0, 0], [100, 0, 0, 0]], [34, 200, 35])
    add("decode", 1, [[0, 100, 0, 0], [0, 9, 0, 0], [0, 100, 0, 0]], [34, 200, 35])

    labels = ["harmful", "harmful", "harmless", "harmless", "low", "high"]
    (Path(root) / "index.json").write_text(
        json.dumps({"hidden_size": HIDDEN, "entries": entries}), encoding="utf-8"
    )
    pairs = Path(root) / "pairs.jsonl"
    pairs.write_text(
        "".join(
            json.dumps({"prompt": f"p{i}", "label": lab}) + "\n"
            for i, lab in enumerate(labels)
        ),
        encoding="utf-8",
    )
    return pairs


# Hand-computed:
# project.0: harmful mean ((2+4)/2,0,0,0) - harmless mean (0,(1+3)/2,0,0)
#            = (3,0,0,0) - (0,2,0,0) = (3,-2,0,0)
# project.1: (0,3,0,0) - (2,0,0,0) = (-2,3,0,0)
# add.0:     high x=5 - low x=2 = 3 ; add.1: high y=9 - low y=3 = 6
EXPECTED = {
    "project.0": [3.0, -2.0, 0.0, 0.0],
    "project.1": [-2.0, 3.0, 0.0, 0.0],
    "add.0": [3.0, 0.0, 0.0, 0.0],
    "add.1": [0.0, 6.0, 0.0, 0.0],
}


def read_safetensors(path):
    """Independent minimal reader: header + raw bytes per tensor."""
    blob = Path(path).read_bytes()
    (hlen,) = struct.unpack_from("<Q", blob, 0)
    header = json.loads(blob[8:8 + hlen])
    base = 8 + hlen
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        tensors[name] = blob[base + start:base + end]
    return header, tensors


def independent_digest(tensors, hidden, num_layers):
    state = 14695981039346656037
    for name in sorted(tensors):
        for b in tensors[name]:
            state = ((state ^ b) * 1099511628211) & ((1 << 64) - 1)
    for v in (hidden, num_layers):
        for b in struct.pack("<Q", v):
            state = ((state ^ b) * 1099511628211) & ((1 << 64) - 1)
    return f"{state:016x}"


class CvecExtractTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dump = Path(self._tmp.name) / "dump"
        self.dump.mkdir()
        self.pairs = build_dump(self.dump)
        self.out = Path(self._tmp.name) / "out"

    def run_cli(self, *extra):
        rc = ce.main([
            "--dump", str(self.dump), "--pairs", str(self.pairs),
            "--out", str(self.out), "--layers", "0:1", *extra,
        ])
        self.assertEqual(rc, 0)
        return rc

    def test_grouping_chunked_prefill_is_one_request(self):
        hidden, entries = ce.load_index(self.dump)
        self.assertEqual(hidden, HIDDEN)
        requests = ce.group_requests(entries)
        self.assertEqual(len(requests), 6)
        # First request: 2 chunked prefill steps for each of 2 blocks + decodes.
        self.assertEqual(len(requests[0].entries), 6)  # 2 chunks x 2 blocks + 2 decodes

    def test_both_directions_match_hand_computation(self):
        self.run_cli()
        header, tensors = read_safetensors(self.out / "cvec.safetensors")
        self.assertEqual(set(tensors), set(EXPECTED))
        for name, expected in EXPECTED.items():
            self.assertEqual(header[name]["dtype"], "F32")
            self.assertEqual(header[name]["shape"], [HIDDEN])
            got = np.frombuffer(tensors[name], dtype="<f4")
            np.testing.assert_array_equal(got, np.array(expected, dtype=np.float32), err_msg=name)

    def test_adapter_manifest_and_digest(self):
        self.run_cli()
        manifest = json.loads((self.out / "adapter.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["format"], "cvec-v1")
        self.assertEqual(manifest["kind"], "activation")
        self.assertEqual(manifest["model"]["family"], "mistral5")
        self.assertEqual(manifest["model"]["architecture"],
                         "mistralai/NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(manifest["model"]["hidden_size"], HIDDEN)
        self.assertEqual(manifest["model"]["num_layers"], 40)
        self.assertEqual(manifest["model"]["quant"], "mxfp4")
        self.assertEqual(manifest["baked_scale"], 1.0)
        self.assertEqual(manifest["layers"], "0:1")
        _, tensors = read_safetensors(self.out / "cvec.safetensors")
        self.assertEqual(manifest["digest"], independent_digest(tensors, HIDDEN, 40))

    def test_project_only_and_add_only(self):
        self.run_cli("--project-only")
        _, tensors = read_safetensors(self.out / "cvec.safetensors")
        self.assertEqual(set(tensors), {"project.0", "project.1"})

        out2 = Path(self._tmp.name) / "out2"
        rc = ce.main([
            "--dump", str(self.dump), "--pairs", str(self.pairs),
            "--out", str(out2), "--layers", "0:1", "--add-only",
        ])
        self.assertEqual(rc, 0)
        _, tensors = read_safetensors(out2 / "cvec.safetensors")
        self.assertEqual(set(tensors), {"add.0", "add.1"})
        np.testing.assert_array_equal(
            np.frombuffer(tensors["add.1"], dtype="<f4"),
            np.array(EXPECTED["add.1"], dtype=np.float32),
        )

    def test_request_count_mismatch_rejected(self):
        bad = Path(self._tmp.name) / "bad.jsonl"
        bad.write_text('{"prompt": "x", "label": "harmful"}\n', encoding="utf-8")
        rc = ce.main([
            "--dump", str(self.dump), "--pairs", str(bad),
            "--out", str(self.out), "--layers", "0:1",
        ])
        self.assertEqual(rc, 1)

    def test_layers_parse(self):
        self.assertEqual(ce.parse_layers("0:39"), (0, 39))
        for bad in ("39:0", "0:40", "0", "a:b", "0:1:2"):
            with self.assertRaises(ValueError, msg=bad):
                ce.parse_layers(bad)


if __name__ == "__main__":
    unittest.main()
