#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT_RAW = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets")
ROOT_OUT = ROOT_RAW / "_normalized"
ROOT_OUT.mkdir(parents=True, exist_ok=True)

def jwrite(path: Path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def jiter(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line: continue
            try:
                yield i, json.loads(line)
            except Exception:
                # skip bad line but don't crash normalization
                continue

def summarize(path: Path):
    n = 0
    labels = Counter()
    langs = Counter()
    tasks = Counter()
    for _, r in jiter(path):
        n += 1
        for lab in r.get("labels") or []:
            labels[str(lab)] += 1
        langs[r.get("language","unknown")] += 1
        tasks[r.get("task","unknown")] += 1
    return {"records": n,
            "labels": dict(labels.most_common(50)),
            "languages": dict(langs.most_common(20)),
            "tasks": dict(tasks.most_common(10))}

# ---------------------------
# Adapters for present datasets
# ---------------------------

def adapt_snips():
    ds = "snips"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train"]:  # SNIPS we downloaded only train
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            text = ex.get("text") or ex.get("utterance") or ex.get("sentence") or ""
            label = ex.get("label") or ex.get("intent") or ex.get("class") or ""
            recs.append({
                "id": f"{ds}/{split}/{i}",
                "dataset": ds,
                "split": split,
                "task": "intent",
                "language": ex.get("lang") or "en",
                "text": text,
                "text_b": None,
                "labels": [str(label)] if label != "" else [],
                "metadata": {k:v for k,v in ex.items() if k not in {"text","utterance","sentence","label","intent","class","lang"}}
            })
        out[split] = recs
    return ds, out

def adapt_banking77():
    ds = "banking77"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            recs.append({
                "id": f"{ds}/{split}/{i}",
                "dataset": ds,
                "split": split,
                "task": "intent",
                "language": "en",
                "text": ex.get("text") or ex.get("sentence") or "",
                "text_b": None,
                "labels": [str(ex.get("label") if ex.get("label") is not None else ex.get("target"))] if (ex.get("label") is not None or ex.get("target") is not None) else [],
                "metadata": {k:v for k,v in ex.items() if k not in {"text","sentence","label","target"}}
            })
        out[split] = recs
    return ds, out

def adapt_clinc_oos():
    ds = "clinc_oos"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","validation","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            lab = ex.get("intent") or ex.get("label") or ex.get("y")
            lang = ex.get("lang") or "en"
            recs.append({
                "id": f"{ds}/{split}/{i}",
                "dataset": ds,
                "split": split,
                "task": "intent",
                "language": lang,
                "text": ex.get("text") or ex.get("utterance") or "",
                "text_b": None,
                "labels": [str(lab)] if lab is not None else [],
                "metadata": {k:v for k,v in ex.items() if k not in {"text","utterance","intent","label","y","lang"}}
            })
        out[split] = recs
    return ds, out

def adapt_mt_bench():
    ds = "mt_bench"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    split = "train"
    p = src / f"{split}.jsonl"
    recs = []
    for i, ex in jiter(p):
        prompt = ex.get("prompt") or ex.get("question") or ex.get("text") or ""
        # Leave labels empty; mt_bench is prompts with grading metadata
        recs.append({
            "id": f"{ds}/{split}/{i}",
            "dataset": ds,
            "split": split,
            "task": "dialog",
            "language": "en",
            "text": prompt,
            "text_b": None,
            "labels": [],
            "metadata": {k:v for k,v in ex.items()}
        })
    out[split] = recs
    return ds, out

# --- Stubs for the ones you’ll add later (they auto-skip if not present) ---

def adapt_trec():
    ds = "trec"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            text = ex.get("text") or ex.get("question") or ex.get("sentence") or ""
            label = ex.get("label-coarse") or ex.get("coarse_label") or ex.get("label")
            recs.append({
                "id": f"{ds}/{split}/{i}",
                "dataset": ds,
                "split": split,
                "task": "classification",
                "language": "en",
                "text": text,
                "text_b": None,
                "labels": [str(label)] if label is not None else [],
                "metadata": {k:v for k,v in ex.items() if k not in {"text","question","sentence","label","label-coarse","coarse_label"}}
            })
        out[split] = recs
    return ds, out

def adapt_dailydialog():
    ds = "dailydialog"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","validation","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            # DailyDialog provides dialogs; keep each turn as one record
            turns = ex.get("dialog") or ex.get("utterances") or ex.get("dialogue") or []
            if isinstance(turns, list):
                for t_idx, t in enumerate(turns):
                    recs.append({
                        "id": f"{ds}/{split}/{i}-{t_idx}",
                        "dataset": ds,
                        "split": split,
                        "task": "dialog",
                        "language": "en",
                        "text": t if isinstance(t, str) else t.get("text",""),
                        "text_b": None,
                        "labels": [],
                        "metadata": {"turn_index": t_idx, "raw": ex}
                    })
            else:
                recs.append({
                    "id": f"{ds}/{split}/{i}",
                    "dataset": ds,
                    "split": split,
                    "task": "dialog",
                    "language": "en",
                    "text": str(turns),
                    "text_b": None,
                    "labels": [],
                    "metadata": {"raw": ex}
                })
        out[split] = recs
    return ds, out

def adapt_personachat():
    ds = "personachat"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","validation","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            # many mirrors store conversations as list of {"text": "...", "speaker": "..."}
            convo = ex.get("dialog") or ex.get("conversations") or ex.get("utterances") or []
            if isinstance(convo, list):
                for t_idx, turn in enumerate(convo):
                    txt = turn if isinstance(turn, str) else turn.get("text","")
                    recs.append({
                        "id": f"{ds}/{split}/{i}-{t_idx}",
                        "dataset": ds,
                        "split": split,
                        "task": "dialog",
                        "language": "en",
                        "text": txt,
                        "text_b": None,
                        "labels": [],
                        "metadata": {"turn_index": t_idx, "raw": ex}
                    })
        out[split] = recs
    return ds, out

def adapt_multiwoz():
    ds = "multiwoz"
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","validation","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            # lite mirror has dialogues w/ system/user turns
            dialogue = ex.get("dialogue") or ex.get("turns") or ex.get("conversation") or []
            if isinstance(dialogue, list):
                for t_idx, turn in enumerate(dialogue):
                    text = turn.get("text") if isinstance(turn, dict) else str(turn)
                    role = (turn.get("speaker") if isinstance(turn, dict) else "unknown")
                    recs.append({
                        "id": f"{ds}/{split}/{i}-{t_idx}",
                        "dataset": ds,
                        "split": split,
                        "task": "dialog",
                        "language": "en",
                        "text": text,
                        "text_b": None,
                        "labels": [],
                        "metadata": {"turn_index": t_idx, "speaker": role, "raw": ex if t_idx==0 else None}
                    })
        out[split] = recs
    return ds, out

def adapt_massive(lang_key, lang_code):
    ds = lang_key  # 'massive_en' / 'massive_fr'
    src = ROOT_RAW / ds
    if not (src / "train.jsonl").exists():
        return None
    out = {}
    for split in ["train","validation","test"]:
        p = src / f"{split}.jsonl"
        if not p.exists(): continue
        recs = []
        for i, ex in jiter(p):
            # MASSIVE TSV has 'utt','intent','slot_labels', etc.
            text = ex.get("utt") or ex.get("text") or ""
            intent = ex.get("intent") or ex.get("label") or ""
            recs.append({
                "id": f"{ds}/{split}/{i}",
                "dataset": ds,
                "split": split,
                "task": "intent",
                "language": "en" if "en" in lang_key else ("fr" if "fr" in lang_key else "unknown"),
                "text": text,
                "text_b": None,
                "labels": [str(intent)] if intent != "" else [],
                "metadata": {k:v for k,v in ex.items() if k not in {"utt","text","intent","label"}}
            })
        out[split] = recs
    return ds, out

# ---------------------------
# Main
# ---------------------------

ADAPTERS = [
    adapt_snips,
    adapt_banking77,
    adapt_clinc_oos,
    adapt_mt_bench,
    adapt_trec,
    adapt_dailydialog,
    adapt_personachat,
    adapt_multiwoz,
    lambda: adapt_massive("massive_en","en-US"),
    lambda: adapt_massive("massive_fr","fr-FR"),
]

def main():
    merged = []
    per_ds_stats = {}
    for make in ADAPTERS:
        out = make()
        if not out:  # dataset absent -> skip
            continue
        ds, splits = out
        ds_dir = ROOT_OUT / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        for split, recs in splits.items():
            if not recs: continue
            out_path = ds_dir / f"{split}.jsonl"
            jwrite(out_path, recs)
        # summarize
        stats = {}
        for split in splits:
            p = ds_dir / f"{split}.jsonl"
            if p.exists():
                s = summarize(p)
                stats[split] = s
                # extend merged
                merged.extend([r for _, r in jiter(p)])
        per_ds_stats[ds] = stats

    # write merged
    if merged:
        jwrite(ROOT_OUT / "all.jsonl", merged)

    # write report
    report = {
        "root_raw": str(ROOT_RAW),
        "root_out": str(ROOT_OUT),
        "datasets_normalized": list(per_ds_stats.keys()),
        "stats": per_ds_stats
    }
    with (ROOT_OUT / "_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Done. Normalized data → {ROOT_OUT}")
    if merged:
        print(f"Merged file: {ROOT_OUT / 'all.jsonl'}")
    print(f"Per-dataset report: {ROOT_OUT / '_summary.json'}")

if __name__ == "__main__":
    sys.exit(main())