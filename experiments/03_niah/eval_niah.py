#!/usr/bin/env python3
"""Package 03 — NIAH (Needle-in-a-Haystack) evaluation.
Evaluates NIAH at context 512, 1024, 2048, 4096, with 5 needle positions.
Saves each sample, expected answer, prediction, and score.

Outputs: experiment_results/niah/result.json + result.csv
Exit code: 0 = PASS, 1 = FAIL.
"""
import json
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.model.model import MiniLLM
from src.config import load_config
from src.eval.niah import run_niah_case
from src.generate import InferenceEngine
from tokenizers import Tokenizer


def main():
    device = torch.device("cuda:0")
    results = []

    # Load the model
    ck = torch.load("checkpoints/dense_129m_best.pt", map_location="cpu", weights_only=False)
    model = MiniLLM(ck["model_cfg"])
    model.load_state_dict(ck["model"])
    model.bfloat16()
    model.to(device)
    model.eval()

    # Create the inference engine (run_niah_case expects an InferenceEngine, not a MiniLLM)
    engine = InferenceEngine(model, device)

    # Load the tokenizer
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")

    # Load the corpus
    with open("data/corpus/val.txt") as f:
        corpus = f.read()

    # NIAH at context 512, 1024, 2048, 4096, with 5 needle positions
    # (unified with the main benchmark: 0.1, 0.25, 0.5, 0.75, 0.9)
    context_lengths = [512, 1024, 2048, 4096]
    needle_positions = [0.1, 0.25, 0.5, 0.75, 0.9]
    max_new = 10

    n_samples = len(context_lengths) * len(needle_positions)
    print(f"NIAH: {n_samples} samples, context lengths={context_lengths}, "
          f"needle positions={needle_positions}, max_new={max_new}")

    for ctx_len in context_lengths:
        for pos in needle_positions:
            r = run_niah_case(tok, corpus, engine, device, ctx_len, pos, seed=42, max_new=max_new)
            results.append(r)
            print(f"  ctx={ctx_len}, pos={pos:.2f}: status={r['status']}, exact_match={r.get('exact_match', False)}")

    # Compute accuracy (excluding invalid cases)
    scored = [r for r in results if r["status"] != "invalid"]
    n_correct = sum(1 for r in results if r["status"] == "correct")
    n_invalid = sum(1 for r in results if r["status"] == "invalid")
    accuracy = (n_correct / len(scored)) if scored else None
    print(f"NIAH accuracy: {accuracy:.3f} over {len(scored)} scored "
          f"({n_invalid} invalid, {n_correct} correct)" if accuracy is not None
          else f"NIAH: all {len(results)} cases invalid")

    # Write results
    out_dir = "experiment_results/niah"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump({"results": results, "accuracy": accuracy,
                   "n_samples": n_samples, "n_scored": len(scored),
                   "n_correct": n_correct, "n_invalid": n_invalid,
                   "context_lengths": context_lengths,
                   "needle_positions": needle_positions,
                   "max_new": max_new}, f, indent=2)
    with open(os.path.join(out_dir, "result.csv"), "w") as f:
        f.write("context_length,needle_position,status,exact_match,needle,prediction\n")
        for r in results:
            f.write(f"{r['context_length']},{r['needle_position']:.2f},{r['status']},{r.get('exact_match', False)},{r.get('needle', '')},{r.get('prediction', '')}\n")
    print(f"Results written to {out_dir}/")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"RESULT: FAIL — {type(e).__name__}: {e}")
        sys.exit(1)
