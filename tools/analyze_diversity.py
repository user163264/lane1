#!/usr/bin/env python3
import json, hashlib, statistics
from pathlib import Path
from collections import Counter

ROOT = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets/_normalized")

def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def sha1_text(s: str) -> str:
    return hashlib.sha1((s or "").encode("utf-8")).hexdigest()

def coerce_text(obj) -> str:
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        try:
            return " ".join(map(str, obj))
        except Exception:
            return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return str(obj)

# ---------------- PersonaChat extraction (HF shape) ----------------
def extract_personachat_dialog(row: dict) -> dict | None:
    """
    Returns a dict with keys:
      - turns: list[str] (deduped union of all history entries)
      - turn_count: int (max len(history) across utterances)
      - persona_lines: int
    or None if this row isn't in the expected PersonaChat shape.
    """
    md = row.get("metadata") or {}
    raw = md.get("raw") or {}
    utts = raw.get("utterances")
    if not isinstance(utts, list) or not utts:
        return None

    # Collect all history entries; use max history length as dialog length
    all_hist_entries = []
    max_hist_len = 0
    for u in utts:
        if not isinstance(u, dict):
            continue
        hist = u.get("history")
        if isinstance(hist, list):
            max_hist_len = max(max_hist_len, len(hist))
            for h in hist:
                hs = coerce_text(h).strip()
                if hs:
                    all_hist_entries.append(hs)

    # De-duplicate while preserving order (histories repeat across utterances)
    seen = set()
    turns = []
    for t in all_hist_entries:
        if t not in seen:
            seen.add(t)
            turns.append(t)

    persona_lines = 0
    if isinstance(raw.get("personality"), list):
        persona_lines = sum(1 for x in raw["personality"] if isinstance(x, str) and x.strip())

    return {
        "turns": turns,
        "turn_count": max_hist_len,
        "persona_lines": persona_lines,
    }

# ---------------- Generic dialogue extraction (fallbacks) ---------
DIALOG_KEYS = ["turns", "dialog", "dialogue", "messages", "utterances", "history"]

def extract_turns_from_generic_metadata(md) -> list[str]:
    if not isinstance(md, dict):
        return []
    for k in DIALOG_KEYS:
        if k in md and isinstance(md[k], list):
            turns = []
            for x in md[k]:
                if isinstance(x, str):
                    turns.append(x)
                elif isinstance(x, dict):
                    txt = x.get("text") or x.get("utterance") or x.get("content") or x.get("value")
                    if isinstance(txt, str):
                        turns.append(txt)
                    elif "speaker" in x and isinstance(x.get("text"), str):
                        turns.append(x["text"])
                    else:
                        turns.append(coerce_text(x))
                elif isinstance(x, (list, tuple)) and len(x) >= 2 and isinstance(x[1], str):
                    turns.append(x[1])
                else:
                    turns.append(coerce_text(x))
            return [t for t in turns if t]
    for k in DIALOG_KEYS:
        if k in md and isinstance(md[k], dict):
            inner = md[k]
            if "turns" in inner and isinstance(inner["turns"], list):
                return [coerce_text(x) for x in inner["turns"]]
    return []

def extract_dialog_turns(row: dict, dataset_name: str) -> list[str]:
    name = (dataset_name or "").lower()
    if "persona" in name and "chat" in name:
        pc = extract_personachat_dialog(row)
        if pc:
            return pc["turns"]
    md_turns = extract_turns_from_generic_metadata(row.get("metadata", {}))
    if md_turns:
        return md_turns
    s = coerce_text(row.get("text")).strip()
    return [s] if s else []

# ---------------- Core analysis ----------------
def analyze_dataset(ds: str):
    out = {}
    for split_file in (ROOT / ds).glob("*.jsonl"):
        split = split_file.stem
        labels, langs = [], []
        n_rows = 0
        has_labels = False

        # labeled corpora
        texts = []

        # dialogue corpora
        dialogs = 0
        total_turns = 0
        turns_per_dialog = []
        turn_lengths_words = []
        persona_lines_total = 0
        dialog_hashes = Counter()

        for row in iter_jsonl(split_file):
            n_rows += 1
            lang = row.get("language")
            if lang: langs.append(lang)

            if isinstance(row.get("labels"), list) and row["labels"]:
                has_labels = True
                labels.append(str(row["labels"][0]))

            # PersonaChat path
            if "persona" in ds.lower() and "chat" in ds.lower():
                pc = extract_personachat_dialog(row)
                if pc and pc["turns"]:
                    dialogs += 1
                    turns = pc["turns"]
                    total_turns += pc["turn_count"] or len(turns)
                    turns_per_dialog.append(pc["turn_count"] or len(turns))
                    persona_lines_total += pc["persona_lines"]
                    for t in turns:
                        turn_lengths_words.append(len(t.split()))
                    dialog_hashes[sha1_text("\n".join(turns))] += 1
                    continue  # don't also treat as single-text
            # generic dialog fallback
            turns = extract_dialog_turns(row, ds)
            if len(turns) > 1 or ("dialog" in (row.get("task") or "")):
                dialogs += 1
                total_turns += len(turns)
                turns_per_dialog.append(len(turns))
                for t in turns:
                    turn_lengths_words.append(len((t or "").split()))
                dialog_hashes[sha1_text("\n".join(turns))] += 1
            else:
                # single-text item for labeled corpora
                txt = coerce_text(row.get("text"))
                if txt:
                    texts.append(txt)

        duplicates = sum(1 for v in dialog_hashes.values() if v > 1)
        lang_counts = dict(Counter(langs))

        info = {
            "n_samples": n_rows,
            "languages": lang_counts,
            "duplicates": duplicates,
            "has_labels": has_labels,
            "n_labels": 0,
            "imbalance_ratio": None,
            "top5_labels": [],
            "rare_labels": [],
            "lengths": {},   # for labeled corpora
        }

        # Labeled stats
        if has_labels:
            counts = Counter(labels)
            info["n_labels"] = len(counts)
            if counts:
                min_c, max_c = min(counts.values()), max(counts.values())
                info["imbalance_ratio"] = round(max_c / max(1, min_c), 2)
            info["top5_labels"] = counts.most_common(5)
            info["rare_labels"] = [lab for lab, c in counts.items() if c < 20]
            if texts:
                lens = [len((t or "").split()) for t in texts]
                lens.sort()
                if lens:
                    p90_idx = max(0, int(0.9 * len(lens)) - 1)
                    info["lengths"] = {
                        "mean_len": round(statistics.mean(lens), 2),
                        "median_len": int(statistics.median(lens)),
                        "p90_len": lens[p90_idx],
                    }

        # Dialogue stats
        if dialogs:
            tp = sorted(turns_per_dialog)
            tl = sorted(turn_lengths_words)
            p90_tp = tp[max(0, int(0.9 * len(tp)) - 1)] if tp else 0
            p90_tl = tl[max(0, int(0.9 * len(tl)) - 1)] if tl else 0
            info["dialogue"] = {
                "n_dialogs": dialogs,
                "total_turns": total_turns,
                "turns_per_dialog": {
                    "mean": round(statistics.mean(turns_per_dialog), 2) if turns_per_dialog else 0,
                    "median": int(statistics.median(turns_per_dialog)) if turns_per_dialog else 0,
                    "p90": p90_tp,
                },
                "turn_word_lengths": {
                    "mean": round(statistics.mean(turn_lengths_words), 2) if turn_lengths_words else 0,
                    "median": int(statistics.median(turn_lengths_words)) if turn_lengths_words else 0,
                    "p90": p90_tl,
                },
            }
            if "persona" in ds.lower() and "chat" in ds.lower():
                info["dialogue"]["avg_persona_lines"] = round(
                    persona_lines_total / max(1, dialogs), 2
                )

        out[split] = info
    return out

def main():
    datasets = sorted(d.name for d in ROOT.iterdir() if d.is_dir() and not d.name.startswith("_"))
    for d in datasets:
        print(f"\n=== {d} ===")
        stats = analyze_dataset(d)
        for split, info in stats.items():
            tag = "labeled" if info["has_labels"] else "unlabeled"
            print(f"  [{split}] ({tag}) n={info['n_samples']} labels={info['n_labels']} imbalance={info['imbalance_ratio']}")
            if info["top5_labels"]:
                print(f"    top5: {info['top5_labels']}")
            if info["rare_labels"]:
                head = info["rare_labels"][:10]
                print(f"    rare (<20): {head}{' ...' if len(info['rare_labels'])>10 else ''}")
            if info["duplicates"]:
                print(f"    duplicates: {info['duplicates']}")
            if info["lengths"]:
                L = info["lengths"]
                print(f"    len(words): mean={L.get('mean_len',0)}, median={L.get('median_len',0)}, p90={L.get('p90_len',0)}")
            if "dialogue" in info:
                D = info["dialogue"]
                tp = D["turns_per_dialog"]; tw = D["turn_word_lengths"]
                extra = f", avg_persona_lines={D['avg_persona_lines']}" if "avg_persona_lines" in D else ""
                print(f"    dialogs={D['n_dialogs']}, total_turns={D['total_turns']}{extra}")
                print(f"    turns/dialog: mean={tp['mean']}, median={tp['median']}, p90={tp['p90']}")
                print(f"    words/turn:   mean={tw['mean']}, median={tw['median']}, p90={tw['p90']}")
            if info["languages"]:
                print(f"    languages: {info['languages']}")

if __name__ == "__main__":
    main()