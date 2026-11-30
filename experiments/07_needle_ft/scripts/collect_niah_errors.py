#!/usr/bin/env python3
"""Needle-FT v2 — Error collection (Track B, 400 held-out samples).

Re-runs the held-out test with the v2 checkpoint (same test samples, prompt,
greedy decoding, max_new=16, KV cache) and records EVERY non-exact-match case
with full details for error analysis:
  sample_id, context_length, needle_depth, expected_code, generated_text,
  extracted_code, exact_match, error_category.

Error categories (assigned from the generated output, evidence-based):
  - no_code          : no CODE-xxxxxx pattern in the output
  - wrong_code       : a CODE-xxxxxx is present but != expected
  - partial_code     : a code-like token is present but malformed/short
  - format_error     : output is not a clean code answer (extra prose)
  - extra_content    : correct code present but with extra text (still scored by
                      substring, so only recorded if NOT exact)
  - other            : anything else

Writes to a NEW file (does NOT overwrite existing results). Device-aware
(cpu/cuda). NO GPU is used when --device cpu.

Usage:
  python3 collect_niah_errors.py --device cpu \
      --ckpt experiments/07_needle_ft/runs/RETRAIN_20261129_120632/checkpoints/needle_ft_v2.pt \
      --run-dir experiments/07_needle_ft/runs/RETRAIN_20261129_120632 \
      --out experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2_errors.json
"""
import argparse
import json
import os
import re
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
from tokenizers import Tokenizer

from src.config import load_config
from src.model.model import MiniLLM
from src.generate import InferenceEngine

MAX_NEW = 16
CODE_RE = re.compile(r"CODE-\d+")


def categorize(expected: str, gen_text: str) -> str:
    codes = CODE_RE.findall(gen_text)
    if not codes:
        # check for partial/malformed code-like tokens
        if re.search(r"CODE-?\d*", gen_text):
            return "partial_code"
        return "no_code"
    if expected in gen_text:
        return "correct"
    if codes and codes[0] == expected:
        return "correct"
    if len(codes) > 1:
        return "extra_content"
    # single wrong code
    return "wrong_code"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N samples (for fixture testing)")
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f"  [ERROR] Output file already exists: {args.out}. Refusing to overwrite.")
        sys.exit(2)

    is_cuda = args.device == "cuda"
    if is_cuda and not torch.cuda.is_available():
        print("ERROR: --device cuda but CUDA is not available.")
        sys.exit(2)
    device = torch.device(args.device)

    print(f"=== Needle-FT v2 Error Collection (Track B) ===")
    print(f"  Device: {args.device}")
    print(f"  Checkpoint: {args.ckpt}")
    print(f"  Output: {args.out}")

    mcfg, tcfg = load_config("config/dense_129m_lc4096_sft.yaml")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "model_cfg" in ck:
        mcfg = ck["model_cfg"]
    if "model" not in ck:
        print("  [ERROR] Checkpoint has no 'model' key.")
        sys.exit(2)
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    if is_cuda:
        model.bfloat16()
    else:
        model.float()
    model.to(device)
    model.eval()
    del ck
    print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

    data_dir = os.path.join(args.run_dir, "data")
    with open(os.path.join(data_dir, "needle_test_v2.json")) as f:
        test_data = json.load(f)
    test_samples = test_data["samples"]
    print(f"  Test: {len(test_samples)} samples")

    tok = Tokenizer.from_file(os.path.join(_ROOT, "data/tokenizer/tokenizer.json"))
    engine = InferenceEngine(model, device, dtype=torch.bfloat16 if is_cuda else torch.float32)

    if args.limit is not None:
        test_samples = test_samples[:args.limit]
        print(f"  [LIMIT] processing only first {len(test_samples)} samples")
    t0 = time.time()
    n_correct = 0
    wrong_cases = []
    by_length = {}
    by_depth = {}
    for i, s in enumerate(test_samples):
        code = s["code"]
        L = s["length"]
        depth = s["depth"]
        inp = torch.tensor(s["prompt_ids"], dtype=torch.long, device=device).unsqueeze(0)
        out = engine.generate(inp, MAX_NEW, temperature=None, use_cache=True)
        gen_ids = out[0, len(s["prompt_ids"]):].tolist()
        gen_text = tok.decode(gen_ids, skip_special_tokens=False)
        correct = code in gen_text
        cat = categorize(code, gen_text)
        n_correct += correct
        by_length.setdefault(L, [0, 0]); by_length[L][1] += 1; by_length[L][0] += correct
        by_depth.setdefault(depth, [0, 0]); by_depth[depth][1] += 1; by_depth[depth][0] += correct
        if not correct:
            wrong_cases.append({
                "sample_id": i,
                "context_length": L,
                "needle_depth": depth,
                "expected_code": code,
                "generated_text": gen_text,
                "extracted_code": CODE_RE.findall(gen_text),
                "exact_match": False,
                "error_category": cat,
            })
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(test_samples)}: {n_correct}/{i+1} correct "
                  f"({time.time()-t0:.0f}s elapsed)")

    # Save
    payload = {
        "benchmark": "needle_ft_v2_error_collection",
        "device": args.device,
        "checkpoint": args.ckpt,
        "n_samples": len(test_samples),
        "n_correct": n_correct,
        "accuracy": n_correct / len(test_samples),
        "max_new_tokens": MAX_NEW,
        "decoding": "greedy",
        "scoring": "substring (code in generated text)",
        "n_wrong": len(wrong_cases),
        "wrong_cases": wrong_cases,
        "by_length": {k: {"correct": v[0], "total": v[1], "accuracy": v[0]/v[1]} for k, v in by_length.items()},
        "by_depth": {k: {"correct": v[0], "total": v[1], "accuracy": v[0]/v[1]} for k, v in by_depth.items()},
        "inference_time_s": time.time() - t0,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  Overall: {n_correct}/{len(test_samples)} = {n_correct/len(test_samples):.4f}")
    print(f"  Wrong cases: {len(wrong_cases)}")
    from collections import Counter
    cat_counts = Counter(c["error_category"] for c in wrong_cases)
    for cat, n in cat_counts.most_common():
        print(f"    {cat}: {n}")
    print(f"  Saved: {args.out}")


if __name__ == "__main__":
    main()
