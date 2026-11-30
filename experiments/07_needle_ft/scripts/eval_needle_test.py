#!/usr/bin/env python3
"""Track B: Held-out needle test evaluator.

Evaluates a checkpoint on the 150 held-out test samples (10 codes x 3 lengths x 5 depths,
disjoint codes from train/val).

For each sample:
  - Greedy generation (max_new_tokens=16, KV cache).
  - Substring scoring: the code appears in the generated text (same as NIAH eval).

Reports:
  - Overall EM accuracy (150 cases).
  - Accuracy by context length (512, 1024, 2048).
  - Accuracy by needle depth (0.1, 0.25, 0.5, 0.75, 0.9).
  - Inference time.

Usage:
  python3 eval_needle_test.py <checkpoint_path> <output_json_path>

Exit code: 0 = success, 1 = error, 2 = config error.
"""
import json
import os
import sys
import time

import torch
from tokenizers import Tokenizer

# Bootstrap (script is at experiments/07_needle_ft/scripts/, so go up 3 levels)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config
from src.model.model import MiniLLM
from src.generate import InferenceEngine

MAX_NEW = 16


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python3 eval_needle_test.py <checkpoint_path> <output_json_path>")
        sys.exit(2)
    ckpt_path = sys.argv[1]
    out_path = sys.argv[2]

    if os.path.exists(out_path):
        print(f"  [ERROR] Output file already exists: {out_path}")
        print(f"  [ERROR] Refusing to overwrite.")
        sys.exit(2)

    print(f"=== Track B: Held-out Needle Test ===")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Output: {out_path}")

    # ---- 1. Load the config and checkpoint ----
    mcfg, tcfg = load_config("config/dense_129m_lc4096_sft.yaml")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Determine the model config (support both checkpoint formats)
    if "model_cfg" in ck:
        mcfg = ck["model_cfg"]
        print(f"  Checkpoint format: original pretrained (has model_cfg)")
    else:
        print(f"  Checkpoint format: standalone (no model_cfg, using config)")

    if "model" not in ck:
        print(f"  [ERROR] Checkpoint has no 'model' key.")
        sys.exit(2)

    n_nan = sum(1 for p in ck["model"].values() if torch.isnan(p).any())
    n_inf = sum(1 for p in ck["model"].values() if torch.isinf(p).any())
    if n_nan > 0 or n_inf > 0:
        print(f"  [ERROR] Checkpoint has NaN/Inf weights (NaN={n_nan}, Inf={n_inf}).")
        sys.exit(2)

    # ---- 2. Load the model ----
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M unique params")

    # ---- 3. Load the test dataset ----
    _RUN_DIR = os.environ.get("NEEDLE_FT_RUN_DIR")
    if _RUN_DIR:
        data_dir = os.path.join(_RUN_DIR, "data")
    else:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    with open(os.path.join(data_dir, "needle_test_v2.json")) as f:
        test_data = json.load(f)
    test_samples = test_data["samples"]
    print(f"  Test: {len(test_samples)} samples")
    assert len(test_samples) == 400, f"Expected 400 test samples, got {len(test_samples)}"

    # ---- 4. Move to device ----
    if not torch.cuda.is_available():
        print("  [ERROR] CUDA is not available. Aborting.")
        sys.exit(2)
    vram_free = torch.cuda.mem_get_info()[0] / 1e9
    if vram_free < 4.0:
        print(f"  [ERROR] Insufficient VRAM ({vram_free:.2f} GB < 4.0 GB). Aborting.")
        sys.exit(2)
    device = torch.device("cuda:0")
    model.to(device)
    print(f"  Device: {device} (VRAM free: {vram_free:.2f} GB)")

    # ---- 5. Run the evaluation ----
    print(f"\n=== Running the held-out test ({len(test_samples)} cases) ===")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    engine = InferenceEngine(model, device)

    t0 = time.time()
    n_correct = 0
    by_length = {}
    by_depth = {}
    errors = []

    for i, s in enumerate(test_samples):
        code = s["code"]
        L = s["length"]
        depth = s["depth"]
        inp = torch.tensor(s["prompt_ids"], dtype=torch.long, device=device).unsqueeze(0)
        try:
            out = engine.generate(inp, MAX_NEW, temperature=None, use_cache=True)
            gen_ids = out[0, len(s["prompt_ids"]):].tolist()
            gen_text = tok.decode(gen_ids, skip_special_tokens=False)
            correct = code in gen_text
        except Exception as e:
            gen_text = f"ERROR: {e}"
            correct = False
            errors.append(f"Sample {i} ({code}, L={L}, depth={depth}): {e}")

        n_correct += correct
        by_length.setdefault(L, [0, 0])
        by_length[L][1] += 1
        by_length[L][0] += correct
        by_depth.setdefault(depth, [0, 0])
        by_depth[depth][1] += 1
        by_depth[depth][0] += correct

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            print(f"  {i + 1}/{len(test_samples)}: {n_correct}/{i + 1} correct "
                  f"({elapsed:.0f}s elapsed)")

    total_time = time.time() - t0

    # ---- 6. Save the results ----
    results = {
        "checkpoint": ckpt_path,
        "n": len(test_samples),
        "n_correct": n_correct,
        "accuracy": n_correct / max(1, len(test_samples)),
        "by_length": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in by_length.items()},
        "by_depth": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in by_depth.items()},
        "inference_time_s": total_time,
        "max_new_tokens": MAX_NEW,
        "scoring": "substring (code in generated text)",
        "errors": errors,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Results ===")
    print(f"  Overall: {n_correct}/{len(test_samples)} = {results['accuracy']:.4f}")
    for L in sorted(by_length):
        v = by_length[L]
        print(f"  L={L}: {v[0]}/{v[1]} = {v[0] / v[1]:.4f}")
    for d in sorted(by_depth):
        v = by_depth[d]
        print(f"  depth={d}: {v[0]}/{v[1]} = {v[0] / v[1]:.4f}")
    print(f"  Inference time: {total_time:.0f}s")
    print(f"  Results saved: {out_path}")
    sys.exit(0)


if __name__ == "__main__":
    main()
