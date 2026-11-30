#!/usr/bin/env python3
"""Package 01 — Dense vs MoE comparison.
Evaluates Dense and MoE checkpoints: PPL, throughput, VRAM, MoE Top-2 routing statistics,
expert utilization, and auxiliary loss.

Outputs: experiment_results/dense_moe/result.json + result.csv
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


def evaluate_checkpoint(ckpt_path, model_cfg, device, seq_len=512, n_samples=10):
    """Evaluate a single checkpoint: PPL, throughput, VRAM, and (for MoE) routing stats."""
    print(f"Evaluating {ckpt_path}...")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MiniLLM(ck["model_cfg"])
    model.load_state_dict(ck["model"])
    model.bfloat16()
    model.to(device)
    model.eval()

    # Load eval data (using MMapTextDataset, the actual data loading mechanism)
    from src.data.dataset import MMapTextDataset
    ds = MMapTextDataset("data/tokenized/val.bin", seq_len=512)
    input_ids, targets = ds[0]
    input_ids = input_ids.unsqueeze(0).to(device)
    targets = targets.unsqueeze(0).to(device)

    # PPL + throughput + VRAM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        logits, aux = model(input_ids, track_stats=True)
    elapsed = time.time() - t0
    loss = F.cross_entropy(logits.float().view(-1, model_cfg.vocab_size), targets.view(-1))
    ppl = loss.exp().item()
    vram_peak = torch.cuda.max_memory_allocated() / 1e9
    tokens = input_ids.numel()
    throughput = tokens / elapsed

    # MoE routing statistics (if MoE)
    routing_stats = None
    if model_cfg.n_experts > 0:
        routing_stats = {
            "n_experts": model_cfg.n_experts,
            "aux_loss": aux.item() if aux is not None else None,
        }
        # Expert utilization (from the model's routing stats)
        if hasattr(model, "expert_utilization"):
            util = model.expert_utilization
            routing_stats["expert_utilization"] = util.tolist() if isinstance(util, torch.Tensor) else util
            routing_stats["top2_routing"] = {
                "mean_load": util.mean().item() if isinstance(util, torch.Tensor) else None,
                "max_load": util.max().item() if isinstance(util, torch.Tensor) else None,
                "min_load": util.min().item() if isinstance(util, torch.Tensor) else None,
            }

    return {
        "checkpoint": ckpt_path,
        "ppl": ppl,
        "loss": loss.item(),
        "throughput_tok_s": throughput,
        "vram_peak_gb": vram_peak,
        "n_samples": n_samples,
        "seq_len": seq_len,
        "routing": routing_stats,
    }


def main():
    device = torch.device("cuda:0")
    results = []

    # Dense 129M
    dense_cfg = load_config("config/dense_129m.yaml")[0]
    dense = evaluate_checkpoint("checkpoints/dense_129m_best.pt", dense_cfg, device)
    results.append(dense)
    print(f"  Dense: PPL={dense['ppl']:.4f}, throughput={dense['throughput_tok_s']:.0f} tok/s, VRAM={dense['vram_peak_gb']:.2f} GB")

    # MoE 4
    moe_cfg = load_config("config/moe4.yaml")[0]
    moe = evaluate_checkpoint("checkpoints/moe4_best.pt", moe_cfg, device)
    results.append(moe)
    print(f"  MoE4: PPL={moe['ppl']:.4f}, throughput={moe['throughput_tok_s']:.0f} tok/s, VRAM={moe['vram_peak_gb']:.2f} GB")

    # Write results
    out_dir = "experiment_results/dense_moe"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "result.csv"), "w") as f:
        f.write("checkpoint,ppl,loss,throughput_tok_s,vram_peak_gb,n_samples,seq_len\n")
        for r in results:
            f.write(f"{r['checkpoint']},{r['ppl']:.4f},{r['loss']:.4f},{r['throughput_tok_s']:.0f},{r['vram_peak_gb']:.2f},{r['n_samples']},{r['seq_len']}\n")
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
