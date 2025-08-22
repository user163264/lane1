# tools/check_label_coverage.py
from pathlib import Path
import json, collections

ROOT = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets/_normalized")

def stat(dataset, split):
    p = ROOT/dataset/f"{split}.jsonl"
    if not p.exists():
        print(f"[skip] {dataset}:{split} missing")
        return
    n=0; labs=collections.Counter()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if isinstance(r.get("labels"), list) and len(r["labels"])==1:
                n+=1; labs[str(r["labels"][0])]+=1
    print(f"{dataset}:{split} -> rows={n}, unique_labels={len(labs)}")
    print("top-10 labels:", labs.most_common(10))

for ds in ["banking77","clinc_oos","snips"]:
    for sp in ["train","validation","test"]:
        stat(ds, sp)