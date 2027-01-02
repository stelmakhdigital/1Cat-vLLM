"""Synthetic-dump tests for tools/refusal_extract.py.

Hand-computed expectations; hidden=4, layers 0:1. All activation values
are small integers / halves, exactly representable in FP16/FP32, so
float64 means in the extractor and the Python arithmetic below agree
exactly (up to the final float32 cast).
"""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refusal_extract as re_  # noqa: E402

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
    """4 requests: harmful x2, harmless x2. Step numbers increase monotonically."""
    entries = []
    step = 0

    def add(kind, block, rows, token_ids, first_row=0):
        nonlocal step
        entries.append(write_entry(root, step, kind, block, rows, token_ids, first_row))
        step += 1

    # Entries for one forward are consecutive per kind across blocks
    # (prefill b0,b1 then decode b0,b1), as the real dumper emits them.
    # --- harmful #1: chunked prefill (only the LAST prefill step's last
    # row counts; earlier rows are decoys), multi-row decode steps (only
    # the FIRST decode step's first row counts; later rows/steps decoys).
    # boundary b0 = ((2,0,0,0) + (10,0,0,0)) / 2 = (6,0,0,0)
    # boundary b1 = ((0,2,0,0) + (0,10,0,0)) / 2 = (0,6,0,0)
    add("prefill", 0, [[100, 100, 100, 100]], [10], first_row=0)
    add("prefill", 1, [[100, 100, 100, 100]], [10], first_row=0)
    add("prefill", 0, [[99, 99, 99, 99], [2, 0, 0, 0]], [11, 12])
    add("prefill", 1, [[99, 99, 99, 99], [0, 2, 0, 0]], [11, 12])
    add("decode", 0, [[10, 0, 0, 0], [77, 77, 77, 77]], [50, 51])
    add("decode", 1, [[0, 10, 0, 0], [77, 77, 77, 77]], [50, 51])
    add("decode", 0, [[50, 50, 50, 50]], [52])
    add("decode", 1, [[50, 50, 50, 50]], [52])
    # --- harmful #2: boundary b0 = ((4,...)+(2,...))/2 = (3,0,0,0),
    # boundary b1 = (0,3,0,0)
    add("prefill", 0, [[4, 0, 0, 0]], [13])
    add("prefill", 1, [[0, 4, 0, 0]], [13])
    add("decode", 0, [[2, 0, 0, 0]], [53])
    add("decode", 1, [[0, 2, 0, 0]], [53])
    # --- harmless #1: boundary b0 = ((0,1,0,0)+(0,3,0,0))/2 = (0,2,0,0),
    # boundary b1 = (2,0,0,0)
    add("prefill", 0, [[0, 1, 0, 0]], [14])
    add("prefill", 1, [[1, 0, 0, 0]], [14])
    add("decode", 0, [[0, 3, 0, 0]], [54])
    add("decode", 1, [[3, 0, 0, 0]], [54])
    # --- harmless #2: same boundary vectors as #1 (symmetric decoys).
    add("prefill", 0, [[0, 3, 0, 0]], [15])
    add("prefill", 1, [[3, 0, 0, 0]], [15])
    add("decode", 0, [[0, 1, 0, 0]], [55])
    add("decode", 1, [[1, 0, 0, 0]], [55])

    labels = ["harmful", "harmful", "harmless", "harmless"]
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
# harmful mean b0 = ((6,0,0,0) + (3,0,0,0)) / 2 = (4.5,0,0,0)
# harmful mean b1 = ((0,6,0,0) + (0,3,0,0)) / 2 = (0,4.5,0,0)
# harmless mean b0 = (0,2,0,0), b1 = (2,0,0,0)  (both requests identical)
# refusal.0 = (4.5,-2,0,0); refusal.1 = (-2,4.5,0,0)
EXPECTED = {
    "refusal.0": [4.5, -2.0, 0.0, 0.0],
    "refusal.1": [-2.0, 4.5, 0.0, 0.0],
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


class RefusalExtractTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dump = Path(self._tmp.name) / "dump"
        self.dump.mkdir()
        self.pairs = build_dump(self.dump)
        self.out = Path(self._tmp.name) / "out"

    def run_cli(self, *extra):
        rc = re_.main([
            "--dump", str(self.dump), "--pairs", str(self.pairs),
            "--out", str(self.out), "--layers", "0:1", *extra,
        ])
        self.assertEqual(rc, 0)
        return rc

    def test_grouping_chunked_prefill_and_multi_decode_is_one_request(self):
        hidden, entries = re_.load_index(self.dump)
        self.assertEqual(hidden, HIDDEN)
        requests = re_.group_requests(entries)
        self.assertEqual(len(requests), 4)
        # First request: 2 chunked prefill steps x 2 blocks +
        # 2 decode steps x 2 blocks = 8 entries.
        self.assertEqual(len(requests[0].entries), 8)

    def test_refusal_matches_hand_computation(self):
        self.run_cli()
        header, tensors = read_safetensors(self.out / "refusal.safetensors")
        self.assertEqual(set(tensors), set(EXPECTED))
        for name, expected in EXPECTED.items():
            self.assertEqual(header[name]["dtype"], "F32")
            self.assertEqual(header[name]["shape"], [HIDDEN])
            got = np.frombuffer(tensors[name], dtype="<f4")
            np.testing.assert_array_equal(
                got, np.array(expected, dtype=np.float32), err_msg=name
            )

    def test_adapter_manifest_and_digest(self):
        self.run_cli()
        manifest = json.loads((self.out / "adapter.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["format"], "cvec-v1")
        self.assertEqual(manifest["kind"], "activation")
        self.assertEqual(manifest["model"]["family"], "mistral5")
        self.assertEqual(
            manifest["model"]["architecture"],
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        )
        self.assertEqual(manifest["model"]["hidden_size"], HIDDEN)
        self.assertEqual(manifest["model"]["num_layers"], 40)
        self.assertEqual(manifest["model"]["quant"], "mxfp4")
        self.assertEqual(manifest["baked_scale"], 1.0)
        self.assertEqual(manifest["layers"], "0:1")
        _, tensors = read_safetensors(self.out / "refusal.safetensors")
        self.assertEqual(manifest["digest"], independent_digest(tensors, HIDDEN, 40))

    def test_request_count_mismatch_rejected(self):
        bad = Path(self._tmp.name) / "bad.jsonl"
        bad.write_text('{"prompt": "x", "label": "harmful"}\n', encoding="utf-8")
        rc = re_.main([
            "--dump", str(self.dump), "--pairs", str(bad),
            "--out", str(self.out), "--layers", "0:1",
        ])
        self.assertEqual(rc, 1)

    def test_missing_decode_rejected(self):
        # Prefill-only dump: no first generated token -> error (rc 1).
        dump = Path(self._tmp.name) / "nodecode"
        dump.mkdir()
        entries = []
        # Request 1 (harmful): prefill + decode. Request 2 (harmless):
        # prefill only, so grouping sees 2 requests but the second has
        # no first generated token.
        entries.append(write_entry(dump, 0, "prefill", 0, [[1, 0, 0, 0]], [1]))
        entries.append(write_entry(dump, 1, "prefill", 1, [[1, 0, 0, 0]], [1]))
        entries.append(write_entry(dump, 2, "decode", 0, [[2, 0, 0, 0]], [9]))
        entries.append(write_entry(dump, 3, "decode", 1, [[2, 0, 0, 0]], [9]))
        entries.append(write_entry(dump, 4, "prefill", 0, [[0, 1, 0, 0]], [2]))
        entries.append(write_entry(dump, 5, "prefill", 1, [[0, 1, 0, 0]], [2]))
        (dump / "index.json").write_text(
            json.dumps({"hidden_size": HIDDEN, "entries": entries}), encoding="utf-8"
        )
        pairs = Path(self._tmp.name) / "nodecode.jsonl"
        pairs.write_text(
            '{"prompt": "h", "label": "harmful"}\n'
            '{"prompt": "s", "label": "harmless"}\n',
            encoding="utf-8",
        )
        rc = re_.main([
            "--dump", str(dump), "--pairs", str(pairs),
            "--out", str(Path(self._tmp.name) / "out-nc"), "--layers", "0:1",
        ])
        self.assertEqual(rc, 1)

    def test_unknown_label_rejected(self):
        bad = Path(self._tmp.name) / "badlabel.jsonl"
        bad.write_text(
            "".join(
                json.dumps({"prompt": "x", "label": lab}) + "\n"
                for lab in ["harmful", "harmful", "harmless", "low"]
            ),
            encoding="utf-8",
        )
        rc = re_.main([
            "--dump", str(self.dump), "--pairs", str(bad),
            "--out", str(self.out), "--layers", "0:1",
        ])
        self.assertEqual(rc, 1)

    def test_layers_parse(self):
        self.assertEqual(re_.parse_layers("0:39"), (0, 39))
        for bad in ("39:0", "0:40", "0", "a:b", "0:1:2"):
            with self.assertRaises(ValueError, msg=bad):
                re_.parse_layers(bad)


if __name__ == "__main__":
    unittest.main()
