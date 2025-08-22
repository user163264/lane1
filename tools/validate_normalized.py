#!/usr/bin/env python3
# tools/validate_normalized.py
import json
from pathlib import Path
import argparse

ROOT_OUT = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets/_normalized")

REQUIRED_DATA_FIELDS = {"id","dataset","split","task","language","text","labels"}
REQUIRED_PREDS_FIELDS = {"id","dataset","split","task","language","text","labels","prediction"}

def iter_dataset_files():
    # Only dataset dirs (no leading underscore)
    for d in ROOT_OUT.iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        for fp in d.glob("*.jsonl"):
            yield fp

def iter_pred_files():
    # Only inside _reports/, and matching *_preds.jsonl
    rep = ROOT_OUT / "_reports"
    if not rep.exists():
        return
    for run_dir in rep.iterdir():
        if not run_dir.is_dir():
            continue
        for fp in run_dir.glob("*_preds.jsonl"):
            yield fp

def check_file(path: Path, required_fields: set[str], max_errors=50) -> int:
    errs = 0
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line=line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                print(f"{path}:{i}: invalid JSON: {e}")
                errs += 1
                if errs >= max_errors: break
                continue
            missing = [k for k in required_fields if k not in obj]
            if missing:
                print(f"{path}:{i}: missing fields: {missing}")
                errs += 1
                if errs >= max_errors: break
    return errs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-reports", action="store_true",
                    help="Also validate prediction files in _reports/ with preds schema.")
    args = ap.parse_args()

    total_errs = 0

    # 1) Validate normalized dataset files
    for fp in iter_dataset_files():
        total_errs += check_file(fp, REQUIRED_DATA_FIELDS)

    # 2) Optionally validate prediction files (different schema)
    if args.include_reports:
        for fp in iter_pred_files():
            total_errs += check_file(fp, REQUIRED_PREDS_FIELDS)

    if total_errs == 0:
        print("✅ All checks passed.")
        return 0
    else:
        print(f"❌ Found {total_errs} issues.")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())