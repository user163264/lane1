#!/usr/bin/env python3
"""
Check required files for Llama base models under a given meta-llama root.

Default root:
  /Users/admin/Documents/lane1/models/base/meta-llama

It validates (for each model dir, e.g., Llama-3.2-3B, Llama-3.1-8B):
  - weights: at least one of:
      * consolidated.*.pth
      * *.safetensors (single or sharded)
  - tokenizer.model
  - params.json
  - checklist.chk (optional, warn if missing)
  - basic size sanity for weight files
"""

import sys, os, argparse, glob

# Reasonable minimum sizes to detect incomplete downloads (in bytes)
MIN_SIZE_TOKENIZER = 500_000        # ~2.2MB typical; flag if smaller than 0.5MB
MIN_SIZE_PARAMS    = 50             # params.json is tiny, just ensure non-zero
MIN_SIZE_WEIGHT    = 50_000_000     # 50MB: catches truncated weights

REQUIRED_FILES = [
    ("tokenizer.model", MIN_SIZE_TOKENIZER, True),
    ("params.json",     MIN_SIZE_PARAMS,    True),
    # checklist.chk is optional (Meta CLI usually includes it)
]

OPTIONAL_FILES = [
    ("checklist.chk", 1, False)
]

def find_weight_files(model_dir: str):
    # Support both Meta CLI (.pth) and HF safetensors (single or sharded)
    patterns = [
        os.path.join(model_dir, "consolidated.*.pth"),
        os.path.join(model_dir, "*.safetensors"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    # Filter out non-files
    files = [f for f in files if os.path.isfile(f)]
    return sorted(files)

def check_file(path: str, min_size: int, required: bool):
    if not os.path.exists(path):
        return (False if required else None, f"missing: {os.path.basename(path)}")
    if not os.path.isfile(path):
        return (False, f"not a file: {os.path.basename(path)}")
    try:
        size = os.path.getsize(path)
    except Exception as e:
        return (False, f"unreadable: {os.path.basename(path)} ({e})")
    if size < min_size:
        return (False, f"suspicious size ({size} B): {os.path.basename(path)}")
    # Check readability
    try:
        with open(path, "rb") as fh:
            fh.read(1)
    except Exception as e:
        return (False, f"cannot open: {os.path.basename(path)} ({e})")
    return (True, f"ok: {os.path.basename(path)} ({size/1_048_576:.2f} MB)")

def check_model_dir(model_dir: str, model_name: str):
    print(f"\n=== Checking {model_name} ===")
    errors = 0
    warnings = 0

    if not os.path.isdir(model_dir):
        print(f"ERROR: model directory not found → {model_dir}")
        return 1

    # Required core files
    for fname, min_size, required in REQUIRED_FILES:
        status, msg = check_file(os.path.join(model_dir, fname), min_size, required)
        if status is False:
            print(f"ERROR: {msg}")
            errors += 1
        elif status is None:
            print(f"WARN: {msg}")
            warnings += 1
        else:
            print(f"OK   : {msg}")

    # Optional files
    for fname, min_size, required in OPTIONAL_FILES:
        status, msg = check_file(os.path.join(model_dir, fname), min_size, required)
        if status is False:
            # optional, so treat as warning
            print(f"WARN: {msg}")
            warnings += 1
        elif status is None:
            print(f"WARN: {msg}")
            warnings += 1
        else:
            print(f"OK   : {msg}")

    # Weights
    weight_files = find_weight_files(model_dir)
    if not weight_files:
        print("ERROR: no weight files found (expected consolidated.*.pth or *.safetensors)")
        errors += 1
    else:
        total_size = 0
        bad = 0
        for wf in weight_files:
            status, msg = check_file(wf, MIN_SIZE_WEIGHT, True)
            if status is False:
                print(f"ERROR: {msg}")
                errors += 1
                bad += 1
            else:
                print(f"OK   : {msg}")
                total_size += os.path.getsize(wf)
        if bad == 0:
            print(f"OK   : weights total size = {total_size/1_073_741_824:.2f} GB")

    # Tokenizer note
    spm = os.path.join(model_dir, "tokenizer.model")
    if os.path.exists(spm):
        print("NOTE : tokenizer.model present (shared across many Llama variants).")

    # Final summary per model
    if errors > 0:
        print(f"→ Result for {model_name}: FAIL ({errors} error(s), {warnings} warning(s))")
        return 1
    else:
        print(f"→ Result for {model_name}: PASS ({warnings} warning(s))")
        return 0

def main():
    parser = argparse.ArgumentParser(description="Check Llama base model files.")
    parser.add_argument(
        "--root",
        default="/Users/admin/Documents/lane1/models/base/meta-llama",
        help="Path to meta-llama root containing model subdirs"
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["Llama-3.2-3B", "Llama-3.1-8B"],
        help="Model directory names to check under --root"
    )
    args = parser.parse_args()

    root = args.root
    if not os.path.isdir(root):
        print(f"ERROR: root not found → {root}")
        sys.exit(2)

    rc = 0
    for m in args.models:
        model_dir = os.path.join(root, m)
        rc |= check_model_dir(model_dir, m)

    if rc == 0:
        print("\nAll requested models look good ✅")
    else:
        print("\nOne or more models have issues ❗")
    sys.exit(rc)

if __name__ == "__main__":
    main()