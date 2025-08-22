#!/usr/bin/env python3
import os, json, csv, re
from pathlib import Path
from typing import List, Dict
from huggingface_hub import snapshot_download

OUT_ROOT = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets")

# MASSIVE repo structure (stable):
# data/<lang>/{train,dev,test}.tsv with tab-separated columns:
#   "utt", "annot_utt", "intent", "slot_labels", ...
# We'll accept .tsv/.csv/.jsonl just in case.

def find_split_files(repo_dir: Path, lang: str, split: str) -> List[Path]:
    patterns = [
        repo_dir / "data" / lang / f"{split}.tsv",
        repo_dir / "data" / lang / f"{split}.csv",
        repo_dir / "data" / lang / f"{split}.jsonl",
        # fallback: any files under data/lang containing split name
        *list((repo_dir / "data" / lang).glob(f"**/*{split}*.*")),
    ]
    seen, files = set(), []
    for p in patterns:
        if isinstance(p, list):
            for x in p:
                if x.exists() and x.is_file() and x.suffix.lower() in {".tsv",".csv",".jsonl"} and str(x) not in seen:
                    files.append(x); seen.add(str(x))
        else:
            if p.exists() and p.is_file() and p.suffix.lower() in {".tsv",".csv",".jsonl"} and str(p) not in seen:
                files.append(p); seen.add(str(p))
    return files

def read_records(path: Path) -> List[Dict]:
    ext = path.suffix.lower()
    recs = []
    if ext == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line=line.strip()
                if line: recs.append(json.loads(line))
    elif ext in {".tsv", ".csv"}:
        delim = "\t" if ext == ".tsv" else ","
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delim)
            for row in reader:
                # normalize keys to lower_snake
                norm = {re.sub(r"[^a-z0-9_]+","", k.strip().lower().replace(" ","_")): v for k,v in row.items()}
                recs.append(norm)
    return recs

def write_jsonl(recs: List[Dict], out_path: Path, cap: int = None) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n=0
    with out_path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n+=1
            if cap and n>=cap: break
    return n

def main():
    lang_configs = [("en-US","massive_en"), ("fr-FR","massive_fr")]
    repo_dir = Path(snapshot_download("AmazonScience/massive"))
    for lang, key in lang_configs:
        for split in ["train","validation","test"]:
            files = find_split_files(repo_dir, lang, split if split!="validation" else "dev")
            # MASSIVE uses "dev" for validation
            if not files and split=="validation":
                files = find_split_files(repo_dir, lang, "dev")
            if not files:
                print(f"[skip] {key}:{split} -> no files found")
                continue

            all_recs = []
            for p in files:
                recs = read_records(p)
                all_recs.extend(recs)
            out = OUT_ROOT / key / f"{split}.jsonl"
            n = write_jsonl(all_recs, out)
            print(f"-> {key}:{split} wrote {n} to {out}")

if __name__ == "__main__":
    main()