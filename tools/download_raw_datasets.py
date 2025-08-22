#!/usr/bin/env python3
import argparse, os, json
from datasets import load_dataset

ROOT = "data/raw"

def save_jsonl(split_ds, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in split_ds:
            f.write(json.dumps({k: ex[k] for k in ex.keys() if not k.startswith("_")}, ensure_ascii=False) + "\n")

def dump_hf(hf_id, subset=None, target_name=None, splits=("train","validation","test")):
    name = target_name or hf_id.split("/")[-1]
    print(f"→ Downloading {hf_id}{'['+subset+']' if subset else ''} → {ROOT}/{name}")
    ds = load_dataset(hf_id, subset) if subset else load_dataset(hf_id)
    for split in splits:
        if split in ds:
            out = os.path.join(ROOT, name, f"{split}.jsonl")
            save_jsonl(ds[split], out)
            print(f"  saved {split} → {out} ({len(ds[split])} rows)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Download all recommended datasets")
    ap.add_argument("--slurp", action="store_true", help="Download SLURP (text annotations via HF)")
    ap.add_argument("--massive", action="store_true", help="Download MASSIVE")
    ap.add_argument("--clinc", action="store_true", help="Download CLINC OOS")
    ap.add_argument("--banking77", action="store_true", help="Download Banking77")
    args = ap.parse_args()

    if not any(vars(args).values()):
        ap.error("Pick at least one: --all, --slurp, --massive, --clinc, --banking77")

    if args.all or args.slurp:
        # Text-only SLURP mirror on HF
        dump_hf("qmeeus/slurp", target_name="slurp", splits=("train","validation","test"))

    if args.all or args.massive:
        # MASSIVE multilingual (AmazonScience)
        dump_hf("AmazonScience/massive", target_name="massive", splits=("train","validation","test"))

    if args.all or args.clinc:
        dump_hf("clinc_oos", target_name="clinc_oos", splits=("train","validation","test"))

    if args.all or args.banking77:
        dump_hf("PolyAI/banking77", target_name="banking77", splits=("train","test"))
    print("✅ Done.")

if __name__ == "__main__":
    main()