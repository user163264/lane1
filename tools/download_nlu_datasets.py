#!/usr/bin/env python3
"""
Phase-2 downloader (patched to handle script-based datasets like MASSIVE without relying on `datasets`):

- MASSIVE (en-US, fr-FR) is fetched via `huggingface_hub.snapshot_download` and converted (TSV/CSV/JSONL -> JSONL).
- All other datasets use `datasets.load_dataset` with retries and streaming fallback.
- Output root: /Users/admin/Documents/semantic_engine/benchmarks/datasets
- Caps via env:
    PHASE_MAX_PER_SPLIT=<int>
    MAX_<DATASET_KEY>_<SPLIT>=<int>    (e.g., MAX_TREC_TRAIN=1000)
"""

import os, sys, json, time, csv
from typing import Optional, Dict, List, Tuple, Iterable
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download, HfFolder

# ---------- Output root ----------
ROOT = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets")
CACHE_ROOT = Path("/Users/admin/Documents/semantic_engine/benchmarks/_hf_cache")

# ---------- Auth + retry ----------
HF_TOKEN = HfFolder.get_token() or os.getenv("HUGGINGFACE_TOKEN")
MAX_RETRIES = int(os.getenv("HF_MAX_RETRIES", "5"))
RETRY_BACKOFF = float(os.getenv("HF_RETRY_BACKOFF", "1.5"))
START_DELAY = float(os.getenv("HF_RETRY_START_DELAY", "1.0"))

# ---------- MASSIVE special handling ----------
MASSIVE_LANGS = {
    "massive_en": "en-US",
    "massive_fr": "fr-FR",
}

# ---------- Split fallbacks ----------
SPLIT_FALLBACKS: Dict[str, Dict[str, List[str]]] = {
    # Phase 1 (still supported)
    "snips": {"train": ["train"]},
    "banking77": {"train": ["train"], "test": ["test"]},
    "clinc_oos": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "mt_bench": {"train": ["train"]},
    # MASSIVE handled via snapshot (dev->validation)
    "massive_en": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "massive_fr": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    # Phase 2
    "multiwoz": {"train": ["train"], "validation": ["validation", "val", "dev"], "test": ["test"]},
    "dailydialog": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "personachat": {"train": ["train"], "validation": ["validation", "valid", "dev"], "test": ["test"]},
    "trec": {"train": ["train"], "test": ["test"]},
    "ambignq": {"train": ["train"], "dev": ["dev", "validation"]},
    "msmarco": {"train": ["train"], "validation": ["validation", "dev"]},
    "tweeteval_emotion": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "tweeteval_sentiment": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "tweeteval_irony": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "tweeteval_offensive": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "paws": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "paws_x_en": {"train": ["train"], "validation": ["validation", "dev"], "test": ["test"]},
    "tydiqa": {"train": ["train"], "validation": ["validation", "dev"]},
}

def resolve_split(dataset_key: str, desired: str) -> List[str]:
    cands = [desired]
    if dataset_key in SPLIT_FALLBACKS and desired in SPLIT_FALLBACKS[dataset_key]:
        for s in SPLIT_FALLBACKS[dataset_key][desired]:
            if s not in cands:
                cands.append(s)
    return cands

# ---------- Registry (repos + splits + configs) ----------
# For MASSIVE we don't use this; handled by special path.
DATASET_REGISTRY: Dict[str, List[Tuple[str, List[str], Optional[List[str]]]]] = {
    # ---- Phase 1 ----
    "snips": [
        ("snips_built_in_intents", ["train"], None),
    ],
    "banking77": [
        ("mteb/banking77", ["train", "test"], None),
        ("PolyAI/banking77", ["train", "test"], None),
    ],
    "clinc_oos": [
        ("clinc_oos", ["train", "validation", "test"], ["plus", "small", "imbalanced"]),
    ],
    "mt_bench": [
        ("HuggingFaceH4/mt_bench_prompts", ["train"], None),
        ("HuggingFaceH4/mt_bench", ["train"], None),
        ("lmsys/mt_bench", ["train"], None),
    ],

    # ---- Phase 2 ----
    "multiwoz": [
        ("baptisteblandin/multiwoz22-lite", ["train", "validation", "test"], None),
    ],
    "dailydialog": [
        ("daily_dialog", ["train", "validation", "test"], None),
        ("Muennighoff/dailydialog", ["train", "validation", "test"], None),
    ],
    "personachat": [
        ("bavard/personachat_truecased", ["train", "validation", "test"], None),
        ("AlekseyKorshuk/persona-chat", ["train", "validation", "test"], None),
    ],
    "trec": [
        ("fancyzhx/trec", ["train", "test"], None),  # CSV-backed mirror
    ],
    "ambignq": [
        ("ambig_qa", ["train", "dev"], None),
        ("google-research-datasets/ambig_qa", ["train", "dev"], None),
    ],
    "msmarco": [
        ("microsoft/ms_marco", ["train", "validation"], ["v1.1", "v2.1"]),
    ],
    "tweeteval_emotion": [
        ("tweet_eval", ["train", "validation", "test"], ["emotion"]),
    ],
    "tweeteval_sentiment": [
        ("tweet_eval", ["train", "validation", "test"], ["sentiment"]),
    ],
    "tweeteval_irony": [
        ("tweet_eval", ["train", "validation", "test"], ["irony"]),
    ],
    "tweeteval_offensive": [
        ("tweet_eval", ["train", "validation", "test"], ["offensive"]),
    ],
    "paws": [
        ("paws", ["train", "validation", "test"], ["labeled_final"]),
    ],
    "paws_x_en": [
        ("paws-x", ["train", "validation", "test"], ["en"]),
    ],
    "tydiqa": [
        ("tydiqa", ["train", "validation"], ["primary_task", "secondary_task"]),
    ],
}

# ---------- Caps & IO ----------
def env_cap_for(dataset_key: str, split: str) -> Optional[int]:
    specific = os.getenv(f"MAX_{dataset_key.upper()}_{split.upper()}")
    if specific:
        try:
            return int(specific)
        except ValueError:
            pass
    generic = os.getenv("PHASE_MAX_PER_SPLIT")
    if generic:
        try:
            return int(generic)
        except ValueError:
            pass
    return None

def to_jsonl(dataset_split, out_path: Path, cap: Optional[int]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in dataset_split:
            if cap is not None and n >= cap:
                break
            # streaming may yield (key, record)
            if isinstance(rec, tuple) and len(rec) == 2 and isinstance(rec[1], dict):
                rec = rec[1]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n

# ---------- Loader with retries + streaming fallback ----------
STREAMING_TRIGGER_SUBSTR = [
    "invalid start byte", "0x8b", "parquet", "arrow", "InvalidChunkLength",
    "gzip", "Failed to read", "File seems to be corrupted"
]

def _load_streaming(repo: str, config: Optional[str], split_candidate: str):
    if config:
        return load_dataset(repo, config, split=split_candidate, token=HF_TOKEN, streaming=True)
    return load_dataset(repo, split=split_candidate, token=HF_TOKEN, streaming=True)

def _load_with_retries(repo: str, config: Optional[str], split_candidate: str):
    delay = START_DELAY
    last_err = None
    tried_streaming = False
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if tried_streaming:
                ds = _load_streaming(repo, config, split_candidate)
            else:
                if config:
                    ds = load_dataset(repo, config, split=split_candidate, token=HF_TOKEN)
                else:
                    ds = load_dataset(repo, split=split_candidate, token=HF_TOKEN)
            return ds
        except Exception as e:
            last_err = e
            msg = str(e)
            if (not tried_streaming) and any(s in msg.lower() for s in [t.lower() for t in STREAMING_TRIGGER_SUBSTR]):
                print(f"     switching to streaming for {repo}::{split_candidate} due to: {e}")
                tried_streaming = True
            is_429 = ("429" in msg) or ("too many requests" in msg.lower())
            is_transient = any(s in msg.lower() for s in [
                "connection reset", "timed out", "temporary failure", "invalidchunklength"
            ])
            if attempt < MAX_RETRIES and (is_429 or is_transient or tried_streaming):
                print(f"     retry {attempt}/{MAX_RETRIES} after error: {e}")
                time.sleep(delay); delay *= RETRY_BACKOFF
                continue
            raise
    if last_err:
        raise last_err

# ---------- MASSIVE: snapshot + convert (no `datasets` scripts) ----------
def _massive_convert_lang(repo_dir: Path, lang: str, out_key: str) -> bool:
    src_lang_dir = repo_dir / "data" / lang
    if not src_lang_dir.exists():
        print(f"   [skip] MASSIVE {lang}: not found at {src_lang_dir}")
        return False

    mapping = {"train": "train", "dev": "validation", "test": "test"}
    ok_any = False

    def read_any(path: Path):
        ext = path.suffix.lower()
        if ext == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        elif ext in (".tsv", ".csv"):
            delim = "\t" if ext == ".tsv" else ","
            with path.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter=delim):
                    yield row

    out_dir = ROOT / out_key
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_src, split_out in mapping.items():
        candidates = [
            src_lang_dir / f"{split_src}.tsv",
            src_lang_dir / f"{split_src}.csv",
            src_lang_dir / f"{split_src}.jsonl",
        ]
        found = [p for p in candidates if p.exists()]
        if not found:
            print(f"   [skip] {out_key}:{split_out} – no file for {split_src}")
            continue

        out_path = out_dir / f"{split_out}.jsonl"
        n = 0
        with out_path.open("w", encoding="utf-8") as f:
            for p in found:
                for rec in read_any(p):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
        print(f"   -> MASSIVE {out_key}:{split_out} wrote {n} lines to {out_path}")
        if n > 0:
            ok_any = True

    if ok_any:
        manifest = {
            "chosen_repo": "AmazonScience/massive",
            "config": lang,
            "splits_attempted": ["train", "validation", "test"],
            "path": str(out_dir.resolve())
        }
        with (out_dir / "_manifest.json").open("w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, ensure_ascii=False)
    return ok_any

def handle_massive(dataset_key: str) -> bool:
    lang = MASSIVE_LANGS[dataset_key]
    print(f"\n==> MASSIVE via snapshot :: {dataset_key} (lang={lang})")
    local_dir = CACHE_ROOT / "massive"
    local_dir.mkdir(parents=True, exist_ok=True)

    # Select only the language folder
    repo_dir = Path(snapshot_download(
        repo_id="AmazonScience/massive",
        repo_type="dataset",
        allow_patterns=[f"data/{lang}/*"],
        local_dir=str(local_dir),
        local_dir_use_symlinks=False
    ))
    return _massive_convert_lang(repo_dir, lang, dataset_key)

# ---------- Generic datasets path ----------
def try_one_spec(name: str, repo: str, splits: List[str], configs: Optional[List[str]]) -> bool:
    target_dir = ROOT / name
    target_dir.mkdir(parents=True, exist_ok=True)
    cfgs_to_try = configs or [None]

    for cfg in cfgs_to_try:
        print(f"\n==> Trying {name} :: repo='{repo}' config='{cfg}'")
        any_ok = False
        attempted: List[str] = []

        for desired_split in splits:
            attempted.append(desired_split)
            split_ok = False
            for split_candidate in resolve_split(name, desired_split):
                cap = env_cap_for(name, desired_split)
                try:
                    ds = _load_with_retries(repo, cfg, split_candidate)
                except Exception as e:
                    print(f"   [skip] {name}:{split_candidate} from {repo} (config={cfg}): {e}")
                    continue

                out_file = target_dir / f"{desired_split}.jsonl"
                print(f"   -> saving {name}:{split_candidate} as {out_file.name}"
                      + (f" (cap={cap})" if cap is not None else ""))
                written = to_jsonl(ds, out_file, cap)
                print(f"      wrote={written}")
                if written == 0:
                    try:
                        out_file.unlink(missing_ok=True)
                        print(f"      ⚠️ 0 records; removed empty file. Trying next fallback.")
                    except Exception as rm_e:
                        print(f"      ⚠️ 0 records; failed to remove empty file: {rm_e}")
                    continue  # try next split candidate / fallback

                split_ok, any_ok = True, True
                break  # this logical split is satisfied

            if not split_ok:
                print(f"   ❌ no usable variant for split '{desired_split}' in {name}")

        if any_ok:
            manifest = {
                "chosen_repo": repo,
                "config": cfg,
                "splits_attempted": attempted,
                "path": str(target_dir.resolve())
            }
            with (target_dir / "_manifest.json").open("w", encoding="utf-8") as mf:
                json.dump(manifest, mf, indent=2, ensure_ascii=False)
            print(f"   ✅ success for {name} using repo='{repo}' config='{cfg}'")
            return True

    print(f"   ❌ no usable splits for {name} across repos/configs tried")
    return False

# ---------- Orchestrator ----------
def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    overall_any = False

    for name in [
        # Phase 1 already working for you; keep in order for reproducibility
        "snips", "banking77", "clinc_oos", "mt_bench",
        # MASSIVE special-case first, so it's clear in logs
        "massive_en", "massive_fr",
        # Phase 2
        "multiwoz", "dailydialog", "personachat", "trec",
        "ambignq", "msmarco",
        "tweeteval_emotion", "tweeteval_sentiment", "tweeteval_irony", "tweeteval_offensive",
        "paws", "paws_x_en", "tydiqa",
    ]:
        print(f"\n==== {name.upper()} ====")

        # MASSIVE handled via snapshot + converter
        if name in MASSIVE_LANGS:
            if handle_massive(name):
                overall_any = True
            else:
                print(f"!! Failed to fetch MASSIVE for '{name}' (lang={MASSIVE_LANGS[name]}).")
            continue

        # Generic datasets via datasets.load_dataset
        candidates = DATASET_REGISTRY.get(name, [])
        success = False
        for repo, splits, configs in candidates:
            if try_one_spec(name, repo, splits, configs):
                success = True
                overall_any = True
                break
        if not success:
            print(f"!! Failed to fetch any usable variant for '{name}'.")

    print(f"\nDone. Root directory: {ROOT}")
    return 0 if overall_any else 1

if __name__ == "__main__":
    sys.exit(main())