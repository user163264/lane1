#!/usr/bin/env python3
# tools/speed_probe.py
import os, sys, json, time
from pathlib import Path

# --- Locate tools/ and add it to sys.path so we can import run_benchmark.py ---
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from run_benchmark import predict_fn  # must be in tools/run_benchmark.py
except Exception as e:
    raise SystemExit(
        "Could not import predict_fn from tools/run_benchmark.py.\n"
        f"Import error: {e}\n"
        "Make sure speed_probe.py and run_benchmark.py are both in the same 'tools/' folder."
    )

# --- Path to your merged normalized file (exists already) ---
ALL_PATH = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets/_normalized/all.jsonl")
if not ALL_PATH.exists():
    raise SystemExit(f"Missing file: {ALL_PATH}")

SAMPLE_N = 500  # adjust if you want a bigger sample

def iter_labeled_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            r = json.loads(line)
            if isinstance(r.get("labels"), list) and len(r["labels"]) == 1:
                yield r

def main():
    # 1) Build a sample of labeled rows
    sample = []
    for r in iter_labeled_rows(ALL_PATH):
        sample.append((r.get("text",""), r.get("text_b")))
        if len(sample) >= SAMPLE_N:
            break
    if not sample:
        raise SystemExit("No labeled rows found in all.jsonl. Did you normalize classification datasets?")

    print(f"sample size: {len(sample)}")

    # 2) Warmup (avoid first-call overheads)
    warm = min(10, len(sample))
    for i in range(warm):
        _ = predict_fn(sample[i][0], sample[i][1])

    # 3) Time the sample
    t0 = time.time()
    for x, xb in sample:
        _ = predict_fn(x, xb)
    t1 = time.time()

    elapsed = t1 - t0
    eps = len(sample) / elapsed if elapsed > 0 else 0.0
    print(f"elapsed={elapsed:.2f}s  ->  {eps:.2f} examples/sec")

    # 4) Count total labeled rows for ETA
    total_labeled = 0
    for _ in iter_labeled_rows(ALL_PATH):
        total_labeled += 1

    eta_sec = total_labeled / eps if eps > 0 else float('inf')
    print(f"total labeled rows: {total_labeled}")
    if eps > 0:
        print(f"estimated wall time for full run: ~{eta_sec/60:.1f} minutes (on this machine)")
    else:
        print("throughput is ~0 ex/s; check your predict_fn or backend")

if __name__ == "__main__":
    main()