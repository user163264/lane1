#!/usr/bin/env python3
"""
Full-featured benchmark runner for LM Studio (OpenAI-compatible API).

- Uses ONLY a user prompt (system prompt is configured inside LM Studio UI).
- Random sampling with fixed seed=42 by default; use --reshuffle for a fresh seed.
- Saves a timestamped run folder with:
    - metrics.json (per dataset/split)
    - <dataset>_<split>_preds.jsonl (schema-complete per-sample rows)
    - <dataset>_<split>_cm.csv (confusion matrix)
    - run_info.json (args + seed + model params)
- Expects normalized datasets in:
    /Users/admin/Documents/semantic_engine/benchmarks/datasets/_normalized/<dataset>/<split>.jsonl

Model output contract (recommended via your LM Studio system prompt):
    {"label":"<ID>", "label_text":"<CANONICAL_TEXT>"}

If JSON parsing/validation fails, we fall back to fuzzy mapping over label_texts.
"""

from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict
import argparse
import json
import random
import re
import time

import requests
from rapidfuzz import process, fuzz


# ---------------- Paths ----------------
ROOT = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets/_normalized")
REPORTS = ROOT / "_reports"
REPORTS.mkdir(parents=True, exist_ok=True)


# ---------------- JSON helpers ----------------
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

def extract_json_object(text: str) -> Optional[dict]:
    """Parse a JSON object from text. Try direct parse; fallback: first {...} block."""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    m = JSON_BLOCK_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# ---------------- Label mapping ----------------
def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", (s or "").lower()).strip()

class FuzzyMapper:
    """
    Map free-text (e.g., model 'label_text') to a canonical label_id using fuzzy matching.
    Robust to empty choices and low similarity.
    """
    def __init__(self, id_to_text: Dict[str, str]):
        self._scorer = fuzz.token_sort_ratio
        # Normalize values; keep IDs as strings
        self.id_to_text = {str(k): (v or str(k)) for k, v in id_to_text.items()}
        self.text_norms = {str(k): norm(v) for k, v in self.id_to_text.items()}
        self._choices = list(self.text_norms.values())
        # reverse map normalized text -> id
        self.rev = {v: k for k, v in self.text_norms.items()}

    def map(self, free_text: str, score_cutoff: int = 60) -> Optional[str]:
        if not free_text or not self._choices:
            return None
        q = norm(free_text)
        if not q:
            return None

        res = process.extractOne(q, self._choices, scorer=self._scorer, score_cutoff=score_cutoff)
        if res is None:
            # Try again without cutoff to always pick *something* if possible
            res = process.extractOne(q, self._choices, scorer=self._scorer)
            if res is None:
                return None
        match_text = res[0]  # (match_text, score, idx)
        return self.rev.get(match_text)


# ---------------- Dataset IO ----------------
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

def list_available_datasets() -> List[str]:
    out = []
    for d in ROOT.iterdir():
        if d.is_dir() and not d.name.startswith("_"):
            if any(p.suffix == ".jsonl" for p in d.glob("*.jsonl")):
                out.append(d.name)
    return sorted(out)

def load_split(dataset: str, split: str) -> List[dict]:
    p = ROOT / dataset / f"{split}.jsonl"
    if not p.exists():
        print(f"[skip] {dataset}:{split} → no file at {p}")
        return []
    return list(iter_jsonl(p))

def load_label_map(dataset: str) -> Dict[str, str]:
    """
    Try to load <dataset>/labels.json (id -> text).
    If missing, return {} and caller can fallback to IDs observed in rows.
    """
    fp = ROOT / dataset / "labels.json"
    if fp.exists():
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


# ---------------- Metrics ----------------
def accuracy(gold: List[str], pred: List[str]) -> float:
    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    return correct / max(1, len(gold))

def macro_f1(gold: List[str], pred: List[str]) -> float:
    labels = sorted(set(gold) | set(pred))
    f1s = []
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        prec = tp / max(1, (tp + fp))
        rec  = tp / max(1, (tp + fn))
        f1   = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        f1s.append(f1)
    return sum(f1s) / max(1, len(f1s))


# ---------------- Prompt & API ----------------
def make_user_prompt(user_text: str, id_to_text: Dict[str, str]) -> str:
    """
    Build the user message listing ID → text pairs and requesting strict JSON.
    OUTPUT RULES: Return ONLY a JSON object with exactly one key 'label'.
    (System prompt is set inside LM Studio, so we only send the user message here.)
    """
    lines = [
        "Classify the following utterance into one of the allowed labels.",
        "",
        "Utterance:",
        user_text,
        "",
        "Allowed labels (ID → text):",
    ]
    for k, v in id_to_text.items():
        lines.append(f"{k} \u2192 {v}")
    lines += [
        "",
        'Return only this JSON (no prose):',
        '{"label":"<ID>", "label_text":"<CANONICAL_TEXT>"}'
    ]
    return "\n".join(lines)


def build_response_format_from_labels(id_to_text: Dict[str, str]) -> dict:
    """
    Build a strict JSON Schema for LM Studio structured output:
    {"label": "<one_of_enum>"}
    - Keys are EXACTLY the dataset's label IDs as strings.
    - No additional keys allowed.
    """
    enum_values = [str(k) for k in id_to_text.keys()]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "intent_label",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "unevaluatedProperties": False,
                "properties": {
                    "label": {
                        "type": "string",
                        "enum": enum_values,
                    }
                },
                "required": ["label"]
            }
        }
    }

def call_lmstudio_user_only(
    model: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    base_url: str = "http://localhost:1234/v1",
    timeout: int = 60,
    response_format: Optional[dict] = None,
) -> Tuple[str, Optional[dict]]:
    """
    Send only a user message (system prompt is configured inside LM Studio).
    Returns raw text and parsed JSON object (if any).
    """
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        # If your LM Studio supports it, uncomment to strongly enforce JSON:
        "response_format": response_format if response_format else {"type": "json_object"},
    }
    try:
        r = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        raw = (data["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        return f"[ERROR] {e}", None
    return raw, extract_json_object(raw)


# ---------------- Sampling ----------------
def sample_rows(rows: List[dict], limit: Optional[int], seed: Optional[int]) -> Tuple[List[dict], Optional[int]]:
    if limit is None or limit >= len(rows):
        return rows, None
    used_seed = seed if seed is not None else random.randrange(1 << 30)
    rng = random.Random(used_seed)
    return rng.sample(rows, limit), used_seed


# ---------------- One dataset/split ----------------
def run_one(
    dataset: str,
    split: str,
    limit: Optional[int],
    sample_seed: Optional[int],
    run_dir: Path,
    model: str,
    temperature: float,
    max_tokens: int,
    base_url: str,
) -> Optional[dict]:
    rows = load_split(dataset, split)
    if not rows:
        return None

    # sample & record seed
    rows, used_seed = sample_rows(rows, limit, sample_seed)
    if used_seed is not None:
        print(f"[INFO] {dataset}:{split} sampling {len(rows)} rows with seed={used_seed}")

    # Build label map (id -> text)
    id_to_text = load_label_map(dataset)
    if not id_to_text:
        # fallback: infer from sampled rows (IDs only)
        observed_ids = sorted({str(r["labels"][0]) for r in rows if isinstance(r.get("labels"), list) and r["labels"]})
        id_to_text = {lab_id: lab_id for lab_id in observed_ids}
    mapper = FuzzyMapper(id_to_text)

    # Prepare outputs
    preds_path = run_dir / f"{dataset}_{split}_preds.jsonl"
    cm_path    = run_dir / f"{dataset}_{split}_cm.csv"

    gold: List[str] = []
    pred: List[str] = []

    with preds_path.open("w", encoding="utf-8") as fout:
        for i, r in enumerate(rows, 1):
            # Only evaluate single-label rows (classification)
            if not (isinstance(r.get("labels"), list) and len(r["labels"]) == 1):
                continue
            g = str(r["labels"][0])
            text = r.get("text", "")

            user_prompt = make_user_prompt(text, id_to_text)
            rf = build_response_format_from_labels(id_to_text)
            raw_text, obj = call_lmstudio_user_only(
                model=model,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                base_url=base_url,
                response_format=rf,
            )

            # Try to read the JSON response
            final_pred: Optional[str] = None
            if isinstance(obj, dict):
                resp_id = obj.get("label")
                resp_txt = obj.get("label_text")
                # Valid if ID is exact and text matches (if provided)
                if resp_id in id_to_text and (resp_txt is None or resp_txt == id_to_text[resp_id]):
                    final_pred = str(resp_id)
                else:
                    # Try fuzzy on label_text or the whole object
                    raw_for_map = resp_txt if resp_txt else json.dumps(obj, ensure_ascii=False)
                    mapped = mapper.map(raw_for_map)
                    if mapped:
                        final_pred = mapped

            # If still none, try fuzzy on raw_text; fallback "NONE"
            if not final_pred:
                mapped = mapper.map(raw_text)
                final_pred = mapped if mapped else "NONE"

            gold.append(g)
            pred.append(final_pred)

            # Schema-complete per-sample row
            schema_row = {
                "id": r.get("id"),
                "dataset": r.get("dataset", dataset),
                "split": r.get("split", split),
                "task": r.get("task", "classification"),
                "language": r.get("language", "unknown"),
                "text": text,
                "text_b": r.get("text_b"),
                "labels": r.get("labels", [g]),
                "prediction": final_pred,
                "raw_response": obj,
                "raw_text": raw_text,
                "metadata": r.get("metadata", {}),
            }
            fout.write(json.dumps(schema_row, ensure_ascii=False) + "\n")

            if i % 50 == 0:
                print(f"  ...{dataset}:{split} processed {i}/{len(rows)}")

    # Metrics
    acc = accuracy(gold, pred)
    f1  = macro_f1(gold, pred)
    print(f"[{dataset}:{split}] n={len(gold)}  acc={acc:.3f}  f1={f1:.3f}")

    # Confusion matrix CSV
    labels_all = sorted(set(gold) | set(pred))
    cm = defaultdict(lambda: defaultdict(int))
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    with cm_path.open("w", encoding="utf-8") as f:
        f.write(",".join(["label"] + labels_all) + "\n")
        for gg in labels_all:
            f.write(",".join([gg] + [str(cm[gg][pp]) for pp in labels_all]) + "\n")

    return {
        "dataset": dataset,
        "split": split,
        "evaluated": len(gold),
        "accuracy": acc,
        "macro_f1": f1,
        "label_set_size": len(id_to_text),
        "sample_seed": used_seed,
        "model": model,
        "backend": "lmstudio",
    }


# ---------------- CLI ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=str, default="auto",
                    help="Comma list (e.g., snips,banking77) or 'auto' to detect from folders.")
    ap.add_argument("--splits", type=str, default="test",
                    help="Comma list like train,validation,test")
    ap.add_argument("--limit", type=int, default=None,
                    help="Max examples per split (random-sampled).")
    ap.add_argument("--reshuffle", action="store_true",
                    help="If set, draw a fresh random seed for sampling.")
    ap.add_argument("--model", type=str, required=True,
                    help="Model name in LM Studio (as shown in UI).")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=32,
                    help="Increase for JSON reliability; 8 can truncate.")
    ap.add_argument("--base-url", type=str, default="http://localhost:1234/v1",
                    help="LM Studio OpenAI-compatible base URL.")
    args = ap.parse_args()

    # dataset list
    datasets = list_available_datasets() if args.datasets == "auto" else [
        d.strip() for d in args.datasets.split(",") if d.strip()
    ]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # seed policy
    global_seed = random.randrange(1 << 30) if args.reshuffle else 42
    print(f"[INFO] Sampling policy: {'RESHUFFLE' if args.reshuffle else 'fixed'}; seed={global_seed}")

    # run folder
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = REPORTS / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # save run info
    run_info = {
        "timestamp": ts,
        "datasets": datasets,
        "splits": splits,
        "limit": args.limit,
        "reshuffle": args.reshuffle,
        "global_sample_seed": global_seed,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    # run
    all_metrics = []
    for ds in datasets:
        for sp in splits:
            m = run_one(
                dataset=ds,
                split=sp,
                limit=args.limit,
                sample_seed=global_seed if args.limit else None,
                run_dir=run_dir,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                base_url=args.base_url,
            )
            if m:
                all_metrics.append(m)

    # write metrics
    (run_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved metrics → {run_dir / 'metrics.json'}")
    print(f"Per-split predictions & confusion matrices → {run_dir}")


if __name__ == "__main__":
    raise SystemExit(main())