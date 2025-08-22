#!/usr/bin/env python3
from datasets import load_dataset
import json, os

outdir = "/Users/admin/Documents/semantic_engine/benchmarks/datasets/massive_en"
os.makedirs(outdir, exist_ok=True)

try:
    ds = load_dataset(
        "AmazonScience/massive", "en-US", split="train",
        trust_remote_code=True  # <-- REQUIRED on datasets v3
    )
except Exception:
    ds = load_dataset(
        "AmazonScience/massive", "en-US", split="train",
        trust_remote_code=True, streaming=True
    )

path = f"{outdir}/train.jsonl"
n = 0
with open(path, "w", encoding="utf-8") as f:
    for rec in ds:
        if isinstance(rec, tuple) and len(rec)==2 and isinstance(rec[1], dict):
            rec = rec[1]
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
        if n >= 200:
            break
print("WROTE", n, "→", path)