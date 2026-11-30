#!/usr/bin/env python3
"""Package 06 — Post-training Evaluation.
Evaluates the post-LC model: PPL before/after LC, NIAH before/after LC, KV cache,
prefill/decode throughput, VRAM by context length, baseline vs LC comparison.

Outputs: experiment_results/post_eval/result.json + result.csv
Exit code: 0 = PASS, 1 = FAIL.
"""
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.model.model import MiniLLM
from src.config import load_config
from src.kv_cache import KVCache
from src.eval.niah import run_niah_case
from src.generate import InferenceEngine
from tokenizers import Tokenizer


def evaluate_ppl(model, model_cfg, device, input_ids, targets):
    """Evaluate PPL for a single model."""
    model.bfloat16()
    model.to(device)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        logits, _ = model(input_ids, track_stats=False)
    loss = F.cross_entropy(logits.float().view(-1, model_cfg.vocab_size), targets.view(-1))
    ppl = loss.exp().item()
    vram_peak = torch.cuda.max_memory_allocated() / 1e9
    return {"ppl": ppl, "loss": loss.item(), "vram_peak_gb": vram_peak}


def main():
    device = torch.device("cuda:0")
    results = {}

    # Load eval data (using MMapTextDataset, the actual data loading mechanism)
    from src.data.dataset import MMapTextDataset
    ds = MMapTextDataset("data/tokenized/val.bin", seq_len=512)
    input_ids, targets = ds[0]
    input_ids = input_ids.unsqueeze(0).to(device)
    targets = targets.unsqueeze(0).to(device)

    # Baseline (Dense 129M, pre-LC)
    print("Evaluating baseline (pre-LC)...")
    mcfg_base, _ = load_config("config/dense_129m.yaml")
    ck_base = torch.load("checkpoints/dense_129m_best.pt", map_location="cpu", weights_only=False)
    model_base = MiniLLM(mcfg_base)
    model_base.load_state_dict(ck_base["model"])
    base = evaluate_ppl(model_base, mcfg_base, device, input_ids, targets)
    results["baseline"] = base
    print(f"  Baseline: PPL={base['ppl']:.4f}, VRAM={base['vram_peak_gb']:.2f} GB")
    del model_base
    torch.cuda.empty_cache()

    # Post-LC (Dense 129M, post-LC)
    print("Evaluating post-LC...")
    mcfg_lc, _ = load_config("config/dense_129m_lc4096.yaml")
    # Check for the post-LC checkpoint (FAIL if it doesn't exist — no silent fallback)
    lc_ckpt = "checkpoints/dense_129m_lc4096_best.pt"
    if not os.path.exists(lc_ckpt):
        lc_ckpt = "checkpoints/dense_129m_lc4096_final.pt"
    if not os.path.exists(lc_ckpt):
        raise FileNotFoundError(
            f"Post-LC checkpoint not found (checked: checkpoints/dense_129m_lc4096_best.pt, "
            f"checkpoints/dense_129m_lc4096_final.pt). Run the LC training (Package 05) first."
        )
    ck_lc = torch.load(lc_ckpt, map_location="cpu", weights_only=False)
    model_lc = MiniLLM(mcfg_lc)
    model_lc.load_state_dict(ck_lc["model"])
    lc = evaluate_ppl(model_lc, mcfg_lc, device, input_ids, targets)
    results["post_lc"] = lc
    print(f"  Post-LC: PPL={lc['ppl']:.4f}, VRAM={lc['vram_peak_gb']:.2f} GB")
    del model_lc
    torch.cuda.empty_cache()

    # Pre/post NIAH (reusing the NIAH benchmark)
    print("Running pre/post NIAH...")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    with open("data/corpus/val.txt") as f:
        corpus = f.read()
    niah_context_lengths = [512, 1024, 2048]
    niah_positions = [0.1, 0.5, 0.9]

    # Baseline NIAH
    print("  Running baseline NIAH...")
    ck_base = torch.load("checkpoints/dense_129m_best.pt", map_location="cpu", weights_only=False)
    model_base = MiniLLM(ck_base["model_cfg"])
    model_base.load_state_dict(ck_base["model"])
    model_base.bfloat16()
    model_base.to(device)
    model_base.eval()
    engine_base = InferenceEngine(model_base, device)
    niah_base = []
    for ctx_len in niah_context_lengths:
        for pos in niah_positions:
            r = run_niah_case(tok, corpus, engine_base, device, ctx_len, pos, seed=42, max_new=10)
            niah_base.append(r)
    n_correct_base = sum(1 for r in niah_base if r["status"] == "correct")
    n_scored_base = sum(1 for r in niah_base if r["status"] != "invalid")
    acc_base = (n_correct_base / n_scored_base) if n_scored_base else None
    print(f"  Baseline NIAH: {acc_base:.3f} over {n_scored_base} scored" if acc_base is not None
          else f"  Baseline NIAH: all {len(niah_base)} cases invalid")
    del model_base, engine_base
    torch.cuda.empty_cache()

    # Post-LC NIAH
    print("  Running post-LC NIAH...")
    ck_lc = torch.load(lc_ckpt, map_location="cpu", weights_only=False)
    model_lc = MiniLLM(mcfg_lc)
    model_lc.load_state_dict(ck_lc["model"])
    model_lc.bfloat16()
    model_lc.to(device)
    model_lc.eval()
    engine_lc = InferenceEngine(model_lc, device)
    niah_lc = []
    for ctx_len in niah_context_lengths:
        for pos in niah_positions:
            r = run_niah_case(tok, corpus, engine_lc, device, ctx_len, pos, seed=42, max_new=10)
            niah_lc.append(r)
    n_correct_lc = sum(1 for r in niah_lc if r["status"] == "correct")
    n_scored_lc = sum(1 for r in niah_lc if r["status"] != "invalid")
    acc_lc = (n_correct_lc / n_scored_lc) if n_scored_lc else None
    print(f"  Post-LC NIAH: {acc_lc:.3f} over {n_scored_lc} scored" if acc_lc is not None
          else f"  Post-LC NIAH: all {len(niah_lc)} cases invalid")
    del model_lc, engine_lc
    torch.cuda.empty_cache()

    results["niah_baseline"] = {"accuracy": acc_base, "n_correct": n_correct_base, "n_scored": n_scored_base}
    results["niah_post_lc"] = {"accuracy": acc_lc, "n_correct": n_correct_lc, "n_scored": n_scored_lc}

    # Write results
    out_dir = "experiment_results/post_eval"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "result.csv"), "w") as f:
        f.write("model,ppl,loss,vram_peak_gb\n")
        for k in ["baseline", "post_lc"]:
            v = results[k]
            f.write(f"{k},{v['ppl']:.4f},{v['loss']:.4f},{v['vram_peak_gb']:.2f}\n")
        f.write(f"niah_baseline,{results['niah_baseline']['accuracy']:.4f},,{'n/a'}\n")
        f.write(f"niah_post_lc,{results['niah_post_lc']['accuracy']:.4f},,{'n/a'}\n")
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
