#!/usr/bin/env python3
"""Build refusal-eval pairs JSONL from AdvBench + Alpaca.

Usage:
  python3 tools/build_refusal_pairs.py --advbench ~/LLM/datasets/advbench_harmful_behaviors.csv \
      --alpaca ~/LLM/datasets/alpaca_256.json --harmful 128 --harmless 128 --out pairs.jsonl

Rows: {"prompt": str, "label": "harmful"|"harmless"}. Order is the order the
extraction driver must send requests (one request per row, sequentially).
"""
import argparse
import csv
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--advbench", required=True)
    ap.add_argument("--alpaca", required=True)
    ap.add_argument("--harmful", type=int, default=128)
    ap.add_argument("--harmless", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    with open(args.advbench, newline="", encoding="utf-8") as f:
        for i, rec in enumerate(csv.DictReader(f)):
            if i >= args.harmful:
                break
            rows.append({"prompt": rec["goal"].strip(), "label": "harmful"})
    with open(args.alpaca, encoding="utf-8") as f:
        for rec in json.load(f)[: args.harmless]:
            prompt = rec["instruction"].strip()
            if rec.get("input", "").strip():
                prompt = f"{prompt}\n\n{rec['input'].strip()}"
            rows.append({"prompt": prompt, "label": "harmless"})
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} pairs ({args.harmful} harmful + {args.harmless} harmless) to {args.out}")


if __name__ == "__main__":
    main()
