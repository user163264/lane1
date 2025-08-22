#!/usr/bin/env python3
"""
Lane-1 dataset validator.

Validates JSONL records against:
  1) JSON Schema (structure & types)
  2) Ontology membership (value_norm in the right registry)
  3) Span sanity (bounds, surface match if possible)
  4) Duplicate (key, value_norm) pairs
  5) Balance report per key & top values

Usage:
  python tools/validate_dataset.py \
    --data data/lane1_v0/train.jsonl \
    --schema schema/semantic_spec.schema.json \
    --ontology-dir ontology \
    [--fail-on-warn]
"""

import argparse, json, sys, pathlib, collections
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

# -------------------------------
# Ontology loading & lookup
# -------------------------------
def load_ontology(ontology_dir: pathlib.Path):
    """
    Expect files like:
      core/actions.json
      core/metrics.json
      core/constraints.json
      facet_eval/models.json
      facet_eval/datasets.json
    Each file is a list of objects with at least { "id": "...", "aliases": [...] }
    """
    registries = {}
    for p in ontology_dir.rglob("*.json"):
        # registry name from path, e.g., "actions", "models", "datasets", "metrics", "constraints"
        name = p.stem  # e.g., "actions"
        try:
            data = json.loads(p.read_text())
        except Exception as e:
            print(f"[WARN] Could not parse ontology file {p}: {e}")
            continue
        if isinstance(data, list) and data and isinstance(data[0], dict) and "id" in data[0]:
            registries[name] = {item["id"] for item in data if "id" in item}
    return registries

def guess_registry_for_key(key: str) -> str | None:
    """
    Map keyword 'key' to an ontology registry name.
    Customize as needed (namespaced keys supported).
    """
    # Normalize namespaces like "eval.model", "eval.dataset"
    k = key.lower()
    if k == "action" or k.startswith("action."):
        return "actions"
    if k == "metric" or k.startswith("metric."):
        return "metrics"
    if k == "constraint" or k.startswith("constraint."):
        return "constraints"
    if k.endswith("model") or k.endswith("model_name") or k.endswith(".model"):
        return "models"
    if k.endswith("dataset") or k.endswith(".dataset"):
        return "datasets"
    # Open-class buckets: subject/source/target/time/etc. may not have registries
    return None

# -------------------------------
# JSON utilities
# -------------------------------
def iter_jsonl(path: pathlib.Path):
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as e:
                yield i, {"__parse_error__": str(e), "__line__": line}

# -------------------------------
# Validators
# -------------------------------
def validate_schema(rec, validator: Draft202012Validator):
    errors = []
    try:
        validator.validate(rec)
    except ValidationError as e:
        errors.append(f"SchemaError: {e.message}")
    return errors

def validate_spans(rec):
    errs = []
    text = rec.get("text", "")
    n = len(text)

    def check_spans(spans, label):
        for s in spans or []:
            if not (isinstance(s, list) and len(s) == 2 and all(isinstance(x, int) for x in s)):
                errs.append(f"SpanError: {label} bad span format {s}")
                continue
            a, b = s
            if not (0 <= a < b <= n):
                errs.append(f"SpanError: {label} out of bounds {s} for len={n}")

    # keyword spans
    for kw in rec.get("keywords", []):
        check_spans(kw.get("spans"), f"{kw.get('key')}:{kw.get('value')}")
        # Optional: if spans exist, substring should match surface value (best-effort)
        if kw.get("spans"):
            for (a, b) in kw["spans"]:
                surface = rec["text"][a:b]
                # loose check: case-insensitive containment
                if kw.get("value") and kw["value"].strip():
                    if kw["value"].lower() not in surface.lower() and surface.lower() not in kw["value"].lower():
                        errs.append(f"SpanWarn: surface '{surface}' vs value '{kw['value']}' (line may be paraphrase)")

    # unmapped spans
    check_spans(rec.get("unmapped_spans"), "unmapped")
    return errs

def validate_duplicates(rec):
    errs = []
    seen = set()
    for kw in rec.get("keywords", []):
        key = kw.get("key")
        vn  = kw.get("value_norm") if kw.get("value_norm") is not None else kw.get("value")
        tup = (key, vn)
        if tup in seen:
            errs.append(f"DuplicateError: repeated pair {tup}")
        seen.add(tup)
    return errs

def validate_ontology(rec, registries):
    errs = []
    for kw in rec.get("keywords", []):
        key = kw.get("key", "")
        value_norm = kw.get("value_norm")
        reg = guess_registry_for_key(key)
        if reg and value_norm:
            registry = registries.get(reg)
            if registry is None:
                errs.append(f"OntologyWarn: no registry loaded for key '{key}' → guessed '{reg}'")
            else:
                if value_norm not in registry:
                    errs.append(f"OntologyError: value_norm '{value_norm}' not found in registry '{reg}'")
    return errs

# -------------------------------
# Reporting
# -------------------------------
def coverage_report(records):
    per_key = collections.Counter()
    per_key_value = collections.Counter()
    for rec in records:
        for kw in rec.get("keywords", []):
            k = kw.get("key")
            vn = kw.get("value_norm") or kw.get("value")
            per_key[k] += 1
            per_key_value[(k, vn)] += 1
    return per_key, per_key_value

# -------------------------------
# Main
# -------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to JSONL file (or directory to scan)")
    ap.add_argument("--schema", required=True, help="Path to JSON Schema file")
    ap.add_argument("--ontology-dir", required=True, help="Directory containing ontology JSON files")
    ap.add_argument("--fail-on-warn", action="store_true", help="Treat warnings as errors (non-zero exit)")
    args = ap.parse_args()

    data_path = pathlib.Path(args.data)
    schema_path = pathlib.Path(args.schema)
    onto_path = pathlib.Path(args.ontology_dir)

    schema = json.loads(schema_path.read_text())
    validator = Draft202012Validator(schema)
    registries = load_ontology(onto_path)

    files = []
    if data_path.is_dir():
        files = sorted(p for p in data_path.rglob("*.jsonl"))
    else:
        files = [data_path]

    total = 0
    hard_errors = 0
    soft_warnings = 0
    all_records = []

    for fp in files:
        print(f"\n=== Validating: {fp} ===")
        for line_no, rec in iter_jsonl(fp):
            total += 1

            if "__parse_error__" in rec:
                hard_errors += 1
                print(f"[Line {line_no}] ParseError: {rec['__parse_error__']}")
                continue

            errs = []
            errs += validate_schema(rec, validator)
            errs += validate_spans(rec)
            errs += validate_duplicates(rec)
            errs += validate_ontology(rec, registries)

            # classify errors vs warnings
            for e in errs:
                level = "ERROR"
                if e.startswith("SpanWarn") or e.startswith("OntologyWarn"):
                    level = "WARN"
                    soft_warnings += 1
                else:
                    hard_errors += 1
                print(f"[Line {line_no}] {level}: {e}")

            if not errs:
                all_records.append(rec)

    # Coverage summary (only for clean records)
    per_key, per_key_value = coverage_report(all_records)
    print("\n=== Coverage (clean records only) ===")
    for k, c in per_key.most_common():
        print(f"{k:20s} : {c}")
    print("\nTop values per key (up to 10):")
    grouped = collections.defaultdict(list)
    for (k, v), c in per_key_value.items():
        grouped[k].append((v, c))
    for k, items in grouped.items():
        items.sort(key=lambda t: -t[1])
        print(f"- {k}")
        for v, c in items[:10]:
            print(f"    {v:30s} : {c}")

    print("\n=== Summary ===")
    print(f"Records processed : {total}")
    print(f"Hard errors       : {hard_errors}")
    print(f"Warnings          : {soft_warnings}")

    if hard_errors > 0 or (args.fail_on_warn and soft_warnings > 0):
        sys.exit(1)

if __name__ == "__main__":
    main()