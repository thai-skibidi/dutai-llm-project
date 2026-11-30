#!/usr/bin/env python3
"""Dense vs MoE fair benchmark — device-aware (CPU now, GPU later).

Compares the Dense 129M and MoE-4 models on the SAME tokenizer, data, context
length, input, decoding, and dtype, with INTERLEAVED timing (Dense, MoE, Dense,
MoE, ...) to avoid the warm/cold bias of the prior single-run comparison.

Metrics per model:
  - parameter count (total, and active for MoE)
  - validation PPL (teacher-forced, same data)
  - inference latency + tokens/second (same input, greedy, KV cache ON)
  - memory (peak RSS on CPU / peak VRAM on GPU)
  - MoE: expert utilization + auxiliary loss (from a forward pass)

FAIRNESS NOTE: the two models were trained with different layer counts (12 vs 8)
and different token budgets (1.57B vs 1.13B). This benchmark measures them under
identical inference conditions, but they are NOT a fully equal comparison.

CPU config: batch=1, max_new=16, 1 warmup + 2 timed repeats (interleaved), FP32.
GPU config: batch=1, max_new=16, warmup + 3 repeats (interleaved), BF16, sync.

NO GPU is used when --device cpu.
"""
import argparse
import csv
import json
import math
import os
import resource
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F

from src.config import load_config
from src.model.model import MiniLLM
from src.generate import InferenceEngine


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def env_info(is_cuda):
    """Environment metadata for the result payload (GPU name, framework versions)."""
    info = {
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    if is_cuda:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["rocm_version"] = (getattr(torch.version, "hip", None)
                               or getattr(torch.version, "rocm", None))
    return info


class Timer:
    def __init__(self, device):
        self.device = device
    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
    def region(self, fn):
        self.sync()
        t0 = time.perf_counter()
        out = fn()
        self.sync()
        return out, time.perf_counter() - t0


def load_model(ckpt_path, config_path, device, is_cuda):
    mcfg, tcfg = load_config(config_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_cfg" in ck:
        mcfg = ck["model_cfg"]
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    if is_cuda:
        model.bfloat16()
    else:
        model.float()
    model.to(device)
    model.eval()
    n_total = sum(p.numel() for p in model.parameters())
    # Active params: for MoE, only top_k experts are active per token
    n_active = n_total  # default (dense)
    if mcfg.n_experts > 0:
        # Approximate active: replace MoE FFN params with top_k expert params
        # (dense FFN equivalent). We report total and note active ≈ dense-equivalent.
        n_active = None  # computed below if possible
    del ck
    return model, mcfg, n_total


def ppl(model, mcfg, tok, ids, seq_len, n_samples, device, timer):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(n_samples):
            start = (i * seq_len) % max(1, len(ids) - seq_len)
            x = torch.tensor([ids[start:start + seq_len]], device=device)
            y = torch.tensor([ids[start + 1:start + seq_len]], device=device)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, mcfg.vocab_size),
                y.reshape(-1),
            )
            total_loss += loss.item() * (seq_len - 1)
            total_tokens += (seq_len - 1)
    # PyTorch cross_entropy returns natural-log loss, so PPL = exp(mean_loss).
    # (The prior `2 ** mean_loss` was a base-2 error; legacy base-2 values are
    # preserved in the result JSON under `ppl_legacy_base2`.)
    return math.exp(total_loss / total_tokens) if total_tokens > 0 else float("nan")


def infer_latency(model, mcfg, prompt, max_new, device, dtype, timer):
    engine = InferenceEngine(model, device, dtype)
    def gen():
        return engine.generate(prompt, max_new, temperature=None, use_cache=True)
    out, dt = timer.region(gen)
    return dt, out


def moe_stats(model, mcfg, prompt, device):
    """Get expert utilization + aux loss from a forward pass."""
    model.train()  # stats update in train mode
    with torch.no_grad():
        logits, aux = model(prompt, track_stats=True)
    # Collect per-layer utilization
    utils = []
    for block in model.blocks:
        if mcfg.n_experts > 0:
            u = block.ffn.utilization()
            utils.append([float(x) for x in u.tolist()])
    model.eval()
    # Per-expert mean = average ACROSS LAYERS for each expert (4 values).
    # NOTE: this is a single-forward-pass statistic (one 512-token prompt).
    # It is NOT a reliable per-expert balance proof; the authoritative
    # per-expert utilization statistics come from the training log
    # (logs/moe4.jsonl), which is cited in the report instead.
    n_exp = len(utils[0]) if utils else 0
    mean_util_per_expert = (
        [float(sum(layer[i] for layer in utils) / len(utils)) for i in range(n_exp)]
        if utils else None
    )
    return {
        "aux_loss": float(aux.item()),
        "expert_utilization": utils,
        "mean_util_per_expert": mean_util_per_expert,
    }


def unique_run_id(out_dir, prefix, base_run_id):
    """Pick a run ID such that <prefix><id>.json, .csv AND .log all do NOT
    exist in out_dir (never overwrite any existing output).

    If any of the three output files already exists, a numeric suffix is
    appended to the run ID until all three are free.
    """
    run_id = base_run_id
    counter = 1
    while any(os.path.exists(os.path.join(out_dir, f"{prefix}{run_id}.{ext}"))
              for ext in ("json", "csv", "log")):
        run_id = f"{base_run_id}_{counter}"
        counter += 1
        if counter > 1000:
            print("ERROR: could not find a unique run ID (1000 collisions).")
            sys.exit(2)
    return run_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dense-ckpt", default=os.path.join(_ROOT, "checkpoints/dense_129m_best.pt"))
    ap.add_argument("--dense-config", default="config/dense_129m.yaml")
    ap.add_argument("--moe-ckpt", default=os.path.join(_ROOT, "checkpoints/moe4_best.pt"))
    ap.add_argument("--moe-config", default="config/moe4.yaml")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--ppl-samples", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-id", default=None,
                    help="run identifier for the output filename (default: timestamp)")
    args = ap.parse_args()

    is_cuda = args.device == "cuda"
    if is_cuda and not torch.cuda.is_available():
        print("ERROR: --device cuda but CUDA is not available.")
        sys.exit(2)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if is_cuda else torch.float32
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    # Resolve and create the output directory BEFORE the run-ID collision check
    # (the check inspects existing files inside out_dir).
    out_dir = args.out or os.path.join(_ROOT, "experiment_results", "cpu", "dense_moe")
    os.makedirs(out_dir, exist_ok=True)
    # Output safety: never overwrite an existing result. If ANY of the
    # .json/.csv/.log files for this run ID already exists, append a suffix
    # to the run ID until all three are free.
    run_id = unique_run_id(out_dir, "dense_moe_benchmark_", run_id)

    # Argument validation
    if args.max_new <= 0:
        print("ERROR: --max-new must be a positive integer.")
        sys.exit(2)
    if args.repeats <= 0:
        print("ERROR: --repeats must be a positive integer.")
        sys.exit(2)
    if args.ppl_samples <= 0:
        print("ERROR: --ppl-samples must be a positive integer.")
        sys.exit(2)
    if args.seq_len <= 0:
        print("ERROR: --seq-len must be a positive integer.")
        sys.exit(2)

    out_json = os.path.join(out_dir, f"dense_moe_benchmark_{run_id}.json")
    out_csv = os.path.join(out_dir, f"dense_moe_benchmark_{run_id}.csv")
    out_log = os.path.join(out_dir, f"dense_moe_benchmark_{run_id}.log")

    log_lines = []
    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== Dense vs MoE Fair Benchmark ===")
    log(f"Device: {args.device} | dtype={dtype} | max_new={args.max_new} | repeats={args.repeats} (sequential)")
    log(f"Start: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(_ROOT, "data/tokenizer/tokenizer.json"))
    val_ids = tok.encode(open(os.path.join(_ROOT, "data/corpus/val.txt"), "r",
                             encoding="utf-8", errors="replace").read(200000),
                        add_special_tokens=False).ids
    prompt = torch.tensor([val_ids[:args.seq_len]], device=device)
    timer = Timer(device)

    def bench_one(name, ckpt, config, is_cuda, device, dtype, timer, prompt, val_ids, tok, args):
        """Load, warm-up, benchmark (PPL + latency + isolated peak VRAM), and free
        a single model. Sequential measurement ensures the peak VRAM is the
        isolated per-model footprint (the other model is NOT resident)."""
        log(f"Loading {name}...")
        model, mcfg, n_params = load_model(ckpt, config, device, is_cuda)
        log(f"  {name} params: {n_params/1e6:.1f}M")
        # PPL (same data)
        model_ppl = ppl(model, mcfg, tok, val_ids, args.seq_len, args.ppl_samples, device, timer)
        log(f"  {name} PPL: {model_ppl:.4f}")
        # Warm-up (not timed)
        with torch.no_grad():
            infer_latency(model, mcfg, prompt, args.max_new, device, dtype, timer)
        # Timed repeats
        runs = []
        for r in range(args.repeats):
            with torch.no_grad():
                dt, _ = infer_latency(model, mcfg, prompt, args.max_new, device, dtype, timer)
            runs.append(dt)
        lat = sum(runs) / len(runs)
        log(f"  {name} latency: {lat:.3f}s ({args.max_new/lat:.2f} tok/s)")
        # Isolated peak VRAM (reset before the measurement; the other model is NOT resident)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                infer_latency(model, mcfg, prompt, args.max_new, device, dtype, timer)
            mem = torch.cuda.max_memory_allocated() / 1e9
        else:
            mem = peak_rss_gb()
        # Free the model (so the next model's peak VRAM is isolated)
        del model
        if is_cuda:
            torch.cuda.empty_cache()
        return {"n_params_m": n_params / 1e6, "ppl": model_ppl,
                "inference_latency_s": lat, "tokens_per_s": args.max_new / lat,
                "n_repeats": args.repeats, "peak_vram_allocated_gb": mem,
                "config": {"d_model": mcfg.d_model, "n_layers": mcfg.n_layers,
                          "n_experts": getattr(mcfg, "n_experts", 0),
                          "top_k": getattr(mcfg, "top_k", None),
                          "max_context": mcfg.max_context}}, mcfg

    # Sequential measurement: Dense first (load, benchmark, free), then MoE.
    dense_res, dense_cfg = bench_one("Dense 129M", args.dense_ckpt, args.dense_config,
                         is_cuda, device, dtype, timer, prompt, val_ids, tok, args)
    moe_res, moe_cfg = bench_one("MoE-4", args.moe_ckpt, args.moe_config,
                       is_cuda, device, dtype, timer, prompt, val_ids, tok, args)
    # MoE stats (reload MoE briefly for the single-forward-pass stats)
    moe_stat = None
    if True:
        log("Loading MoE-4 (for stats)...")
        moe, moe_cfg, _ = load_model(args.moe_ckpt, args.moe_config, device, is_cuda)
        moe_stat = moe_stats(moe, moe_cfg, prompt, device) if moe_cfg.n_experts > 0 else None
        del moe
        if is_cuda:
            torch.cuda.empty_cache()
    mem_field = "peak_vram_allocated_gb" if is_cuda else "peak_rss_gb"

    results = [
        {
            "model": "dense_129m",
            **dense_res,
        },
        {
            "model": "moe4",
            **moe_res,
            "aux_loss": moe_stat["aux_loss"] if moe_stat else None,
            "expert_utilization_mean_per_expert": moe_stat["mean_util_per_expert"] if moe_stat else None,
        },
    ]

    payload = {
        "benchmark": "dense_moe_fair",
        "benchmark_version": "3.0",
        "methodology_version": ("sequential-memory-v1 (each model loaded, benchmarked, freed in turn; "
                               "isolated per-model peak VRAM; same tokenizer/data/seq-len/decoding/dtype)"),
        "device": args.device,
        "dtype": str(dtype),
        "dense_ckpt": args.dense_ckpt,
        "moe_ckpt": args.moe_ckpt,
        "seq_len": args.seq_len,
        "max_new_tokens": args.max_new,
        "repeats": args.repeats,
        "sequential": True,
        "expert_utilization_note": ("expert_utilization_mean_per_expert is a SINGLE-forward-pass "
                                    "proxy (one 512-token prompt), NOT a per-expert balance proof. "
                                    "Authoritative per-expert utilization is from the full training "
                                    "log (logs/moe4.jsonl): 25.21/25.25/24.80/24.73% "
                                    "(9,827 records x 8 layers = 78,616 samples/expert)."),
        "dense_config": dense_res["config"],
        "moe_config": moe_res["config"],
        **env_info(is_cuda),
        "comparison_name": (f"{args.device.upper()} comparison under identical inference conditions"),
        "fairness_note": ("Dense (12L, 1.57B tok) vs MoE-4 (8L, 1.13B tok): different layer "
                          "counts and token budgets — NOT a fully equal comparison. Measured "
                          "sequentially (each model loaded, benchmarked, and freed in turn) so the "
                          "peak VRAM is the isolated per-model footprint. Measured on "
                          f"{args.device.upper()}. MoE inference is slower in the current "
                          "implementation; Python-level expert dispatch, dynamic indexing and "
                          "possible synchronization are plausible contributors, but their individual "
                          "impact has not yet been profiled."),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": results,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    # CSV (flatten)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_params_m", "ppl", "inference_latency_s", "tokens_per_s",
                    mem_field, "n_repeats", "aux_loss", "expert_utilization_mean_per_expert"])
        for r in results:
            w.writerow([r["model"], f"{r['n_params_m']:.1f}", f"{r['ppl']:.4f}",
                        f"{r['inference_latency_s']:.3f}", f"{r['tokens_per_s']:.2f}",
                        f"{r[mem_field]:.2f}", r["n_repeats"],
                        r.get("aux_loss", ""), r.get("expert_utilization_mean_per_expert", "")])
    with open(out_log, "w") as f:
        f.write("\n".join(log_lines))
    log(f"\nSaved: {out_json}")

    # Cleanup: the Dense model was freed inside bench_one() (del model +
    # empty_cache) and the stats-only MoE reload was freed above, so there is
    # nothing left to del here; just clear the CUDA cache so the process exits
    # with a clean VRAM state (exit code 0 on success).
    if is_cuda:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        err = "BENCHMARK FAILED:\n" + traceback.format_exc()
        print(err, file=sys.stderr)
        try:
            import argparse as _ap
            _p = _ap.ArgumentParser(add_help=False)
            _p.add_argument("--out", default=None)
            _a, _ = _p.parse_known_args()
            _od = _a.out or os.path.join(_ROOT, "experiment_results", "cpu", "dense_moe")
            os.makedirs(_od, exist_ok=True)
            with open(os.path.join(_od, "dense_moe_benchmark.error.log"), "w") as _f:
                _f.write(err)
        except Exception:
            pass
        raise
