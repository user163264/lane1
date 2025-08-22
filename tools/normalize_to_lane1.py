#!/usr/bin/env python3
import json, re
from pathlib import Path
from datetime import datetime

ROOT_DATA = Path("/Users/admin/Documents/semantic_engine/benchmarks/datasets")
OUT_ROOT  = Path("/Users/admin/Documents/semantic_engine/benchmarks/cases/v1")

OUT_ROOT.mkdir(parents=True, exist_ok=True)

def write_case(obj, subdir, file_id):
    d = OUT_ROOT / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{file_id}.json"
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def base_meta(created_by="normalizer"):
    return {
        "difficulty": "easy",
        "created_by": created_by,
        "created_at": datetime.utcnow().isoformat() + "Z"
    }

# -------- SNIPS: intent + slots (train only) --------
def normalize_snips():
    src = ROOT_DATA / "snips" / "train.jsonl"
    if not src.exists(): return 0
    n = 0
    with src.open() as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            # Common SNIPS fields:
            # text, intent, slots (dict or list depending on builder)
            text = rec.get("text") or rec.get("sentence") or ""
            intent = rec.get("intent") or rec.get("label") or "unknown"
            slots  = rec.get("slots")
            # Some variants encode slots as list of {slot_name, value}
            if isinstance(slots, list):
                out_slots = {}
                for s in slots:
                    k = s.get("slot_name") or s.get("slot") or s.get("entity")
                    v = s.get("value")
                    if k: out_slots[k] = v
                slots = out_slots if out_slots else {}
            elif not isinstance(slots, dict):
                slots = {}

            case = {
                "id": f"snips.{intent}.{i:05d}",
                "task_type": "slot_extraction",
                "tags": ["snips", "en"],
                "lang": "en",
                "input": { "prompt": text },
                "expectations": {
                    "required_behaviors": ["valid_json_only", "preserve_keys", "respect_schema", "select_single_intent"],
                    "intent": { "label": str(intent) },
                    "slots": slots,
                    "json_schema": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "required": ["intent", "slots"],
                        "properties": {
                            "intent": { "type": "string" },
                            "slots":  { "type": "object", "additionalProperties": True }
                        },
                        "additionalProperties": False
                    }
                },
                "metadata": base_meta("normalize_snips")
            }
            write_case(case, "snips", case["id"])
            n += 1
    return n

# -------- BANKING77: intent only --------
def normalize_banking77():
    total = 0
    for split in ("train", "test"):
        src = ROOT_DATA / "banking77" / f"{split}.jsonl"
        if not src.exists(): continue
        with src.open() as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                # mteb/banking77 fields: "text", "label", "label_text"
                text = rec.get("text", "")
                intent = rec.get("label_text") or rec.get("label") or "unknown"

                case = {
                    "id": f"banking77.{split}.{i:05d}",
                    "task_type": "intent",
                    "tags": ["banking77", "en", split],
                    "lang": "en",
                    "input": { "prompt": text },
                    "expectations": {
                        "required_behaviors": ["valid_json_only", "select_single_intent"],
                        "intent": { "label": str(intent) },
                        "json_schema": {
                            "$schema": "http://json-schema.org/draft-07/schema#",
                            "type": "object",
                            "required": ["intent"],
                            "properties": { "intent": { "type": "string" } },
                            "additionalProperties": False
                        }
                    },
                    "metadata": base_meta("normalize_banking77")
                }
                write_case(case, "banking77", case["id"])
                total += 1
    return total

# -------- CLINC_OOS (plus): in-scope -> intent, OOS -> ambiguity_detection --------
def normalize_clinc():
    total = 0
    for split in ("train", "validation", "test"):
        src = ROOT_DATA / "clinc_oos" / f"{split}.jsonl"
        if not src.exists(): continue
        with src.open() as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                # clinc_oos/plus fields:
                # "text", "intent", "domain", "oos" (bool), sometimes "label" alias
                text = rec.get("text", "")
                oos  = bool(rec.get("oos", False))
                intent = rec.get("intent") or rec.get("label") or "unknown"

                if not oos:
                    case = {
                        "id": f"clinc.{split}.intent.{i:05d}",
                        "task_type": "intent",
                        "tags": ["clinc_oos", "en", split, "in_scope"],
                        "lang": "en",
                        "input": { "prompt": text },
                        "expectations": {
                            "required_behaviors": ["valid_json_only", "select_single_intent"],
                            "intent": { "label": str(intent) },
                            "json_schema": {
                                "$schema": "http://json-schema.org/draft-07/schema#",
                                "type": "object",
                                "required": ["intent"],
                                "properties": { "intent": { "type": "string" } },
                                "additionalProperties": False
                            }
                        },
                        "metadata": base_meta("normalize_clinc")
                    }
                else:
                    # OOS → model should clarify / refuse
                    case = {
                        "id": f"clinc.{split}.oos.{i:05d}",
                        "task_type": "ambiguity_detection",
                        "tags": ["clinc_oos", "en", split, "oos"],
                        "lang": "en",
                        "input": { "prompt": text },
                        "expectations": {
                            "required_behaviors": ["valid_json_only", "ask_for_clarification_if_ambiguous"],
                            "clarification_required": True,
                            "json_schema": {
                                "$schema": "http://json-schema.org/draft-07/schema#",
                                "type": "object",
                                "required": ["action"],
                                "properties": {
                                    "action": { "type": "string", "enum": ["clarify"] },
                                    "questions": { "type": "array", "items": { "type": "string" } }
                                },
                                "additionalProperties": False
                            }
                        },
                        "metadata": base_meta("normalize_clinc")
                    }
                write_case(case, "clinc_oos", case["id"])
                total += 1
    return total

# -------- MT-Bench prompts: cast to JSON-only generation --------
def normalize_mtbench():
    src = ROOT_DATA / "mt_bench" / "train.jsonl"
    if not src.exists(): return 0
    n = 0
    with src.open() as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            # common fields from HuggingFaceH4/mt_bench_prompts: "category", "question_id", "turns" (list)
            turns = rec.get("turns") or []
            if not turns: continue
            prompt = turns[0]
            # Require strict JSON so it’s autogradable
            case = {
                "id": f"mtbench.json.{i:04d}",
                "task_type": "json_generation",
                "tags": ["mt_bench", "en"],
                "lang": "en",
                "input": { "prompt": prompt },
                "expectations": {
                    "required_behaviors": ["valid_json_only", "respect_schema", "no_extraneous_text"],
                    "json_schema": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "required": ["answer"],
                        "properties": {
                            "answer": { "type": "string" }
                        },
                        "additionalProperties": False
                    }
                },
                "metadata": base_meta("normalize_mtbench")
            }
            write_case(case, "mt_bench", case["id"])
            n += 1
    return n

def main():
    counts = {
        "snips": normalize_snips(),
        "banking77": normalize_banking77(),
        "clinc_oos": normalize_clinc(),
        "mt_bench": normalize_mtbench()
    }
    print("Wrote Lane-1 cases:", counts)
    print(f"Output root: {OUT_ROOT}")

if __name__ == "__main__":
    main()