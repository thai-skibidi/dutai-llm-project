#!/usr/bin/env python3
"""Long Context benchmark — device-aware (CPU now, GPU later).

Measures, for each context length L in {512, 1024, 2048, 4096} with the LC4096
checkpoint (RoPE base-frequency scaling x2, max_context 4096):

  - PPL (validation loss, teacher-forced) at context length L  [quality]
  - prefill latency (single forward over L tokens)            [speed]
  - generation latency (16 new tokens, KV cache ON)           [speed]
  - generation tokens/second
  - memory (peak RSS on CPU / peak VRAM on GPU)

Separates QUALITY (PPL) from SPEED (latency/throughput). Uses validation data
for PPL (not the test set, to avoid using test for tuning). Greedy decoding.

CPU config: batch=1, max_new=16, 1 warmup + 1 timed repeat, FP32.
GPU config: batch=1, max_new=16, warmup + 3 repeats, BF16, torch.cuda.synchronize().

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
from src.kv_cache import KVCache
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


def cfg_dict(mcfg):
    """The actual model config used (for reproducibility)."""
    return {
        "d_model": mcfg.d_model,
        "n_layers": mcfg.n_layers,
        "n_heads": mcfg.n_heads,
        "n_kv_heads": getattr(mcfg, "n_kv_heads", None),
        "head_dim": mcfg.head_dim,
        "max_context": mcfg.max_context,
        "rope_ext_factor": getattr(mcfg, "rope_ext_factor", None),
        "vocab_size": getattr(mcfg, "vocab_size", None),
    }


def ppl_at_length(model, cfg, tok, L, n_targets, device, dtype, timer, val_path, max_L):
    """Teacher-forced PPL over a FIXED set of n_targets target positions, with
    at most L tokens of history before each target.

    FAIRNESS: the target positions are the SAME for all context lengths L
    (only the history length varies: min(L, t) tokens before target t). This
    removes the prior confound where each L was evaluated on a different token
    window (different positions and lengths), which made the PPL decrease with
    L uninterpretable.

    Method (method_version = "fixed-target-v1"):
      1. Take a fixed reference window of N = max_L + n_targets tokens (the
         first N tokens of the val corpus).
      2. The target positions are the last n_targets positions of the window
         (identical for all L).
      3. For each target position t, provide the min(L, t) tokens immediately
         before t as history, and compute the loss on the single target token t.
      4. PPL = exp(mean per-target loss) over the n_targets targets.

    The number of targets, their positions, and the aggregation are identical
    across L, so the PPL across L is a fair comparison (same target tokens,
    same task; only the available history length changes).
    """
    text = open(val_path, "r", encoding="utf-8", errors="replace").read(400000)
    ids = tok.encode(text, add_special_tokens=False).ids
    model.eval()
    N = max_L + n_targets
    ids = ids[:N]
    target_positions = list(range(N - n_targets, N))
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for t in target_positions:
            hist_len = min(L, t)
            x = torch.tensor([ids[t - hist_len:t]], device=device)  # (1, hist_len)
            y = torch.tensor([ids[t]], device=device)              # (1,)
            logits, _ = model(x)                                  # (1, hist_len, V)
            # The last logit (position t-1) predicts the target token at t.
            loss = F.cross_entropy(
                logits[:, -1, :].reshape(-1, cfg.vocab_size),
                y.reshape(-1),
            )
            total_loss += loss.item()
            total_tokens += 1
    # PyTorch cross_entropy returns natural-log loss, so PPL = exp(mean_loss).
    ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("nan")
    return ppl


def prefill_latency(model, cfg, prompt, device, timer):
    """Time a single forward over the full prompt (no cache)."""
    def fwd():
        logits, _ = model(prompt)
        return logits
    _, dt = timer.region(fwd)
    return dt


def gen_latency(model, cfg, prompt, max_new, device, dtype, timer):
    """Time a KV-cache-ON generation of max_new tokens."""
    engine = InferenceEngine(model, device, dtype)
    def gen():
        return engine.generate(prompt, max_new, temperature=None, use_cache=True, eos_id=None)
    out, dt = timer.region(gen)
    return dt, out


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
    ap.add_argument("--ckpt", default=os.path.join(_ROOT, "checkpoints/dense_129m_lc4096_final.pt"))
    ap.add_argument("--config", default="config/dense_129m_lc4096.yaml")
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--ppl-samples", type=int, default=None,
                    help="number of target samples for PPL (default: profile-dependent)")
    ap.add_argument("--profile", choices=["quick", "official"], default="quick",
                    help="quick (4 samples, fast check) or official (32 samples, "
                         "more confident PPL; ~8x the time)")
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
    out_dir = args.out or os.path.join(_ROOT, "experiment_results", "cpu", "long_context")
    os.makedirs(out_dir, exist_ok=True)
    # Output safety: never overwrite an existing result. If ANY of the
    # .json/.csv/.log files for this run ID already exists, append a suffix
    # to the run ID until all three are free.
    run_id = unique_run_id(out_dir, "long_context_benchmark_", run_id)

    # Argument validation
    if any(L <= 0 for L in args.lengths):
        print("ERROR: --lengths must be positive integers.")
        sys.exit(2)
    if args.max_new <= 0:
        print("ERROR: --max-new must be a positive integer.")
        sys.exit(2)
    if args.repeats <= 0:
        print("ERROR: --repeats must be a positive integer.")
        sys.exit(2)
    # Profile-based default for ppl_samples (if not explicitly provided).
    if args.ppl_samples is None:
        args.ppl_samples = 4 if args.profile == "quick" else 32
    if args.ppl_samples <= 0:
        print("ERROR: --ppl-samples must be a positive integer.")
        sys.exit(2)

    out_json = os.path.join(out_dir, f"long_context_benchmark_{run_id}.json")
    out_csv = os.path.join(out_dir, f"long_context_benchmark_{run_id}.csv")
    out_log = os.path.join(out_dir, f"long_context_benchmark_{run_id}.log")

    log_lines = []
    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== Long Context Benchmark ===")
    log(f"Device: {args.device} | dtype={dtype} | max_new={args.max_new} | repeats={args.repeats}")
    log(f"Checkpoint: {args.ckpt}")
    log(f"Start: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ck["model_cfg"] if "model_cfg" in ck else load_config(args.config)[0]
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    if is_cuda:
        model.bfloat16()
    else:
        model.float()
    model.to(device)
    model.eval()
    del ck
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(_ROOT, "data/tokenizer/tokenizer.json"))
    timer = Timer(device)
    val_path = os.path.join(_ROOT, "data/corpus/val.txt")

    log(f"Model: d_model={mcfg.d_model}, n_layers={mcfg.n_layers}, max_context={mcfg.max_context}, "
        f"rope_ext_factor={mcfg.rope_ext_factor}")
    log(f"Peak RSS after load: {peak_rss_gb():.2f} GB")

    results = []
    for L in args.lengths:
        # PPL (quality)
        ppl = ppl_at_length(model, mcfg, tok, L, args.ppl_samples, device, dtype, timer, val_path, max_L=max(args.lengths))
        # Prompt of length L
        ids = tok.encode(open(val_path, "r", encoding="utf-8", errors="replace").read(200000),
                        add_special_tokens=False).ids
        prompt = torch.tensor([ids[:L]], device=device)
        # Warmup
        with torch.no_grad():
            _ = prefill_latency(model, mcfg, prompt, device, timer)
            _ = gen_latency(model, mcfg, prompt, args.max_new, device, dtype, timer)
        # Timed (reset peak memory before each L so the peak is per-context-length)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
        pf_runs = []
        gen_runs = []
        for r in range(args.repeats):
            with torch.no_grad():
                pf_runs.append(prefill_latency(model, mcfg, prompt, device, timer))
                gt, _ = gen_latency(model, mcfg, prompt, args.max_new, device, dtype, timer)
                gen_runs.append(gt)
        pf = sum(pf_runs) / len(pf_runs)
        gen = sum(gen_runs) / len(gen_runs)
        mem = ({"peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
               if is_cuda else {"peak_rss_gb": peak_rss_gb()})
        rec = {
            "context_length": L,
            "ppl": ppl,
            "prefill_latency_s": pf,
            "generation_latency_s": gen,
            "n_new_tokens": args.max_new,
            "gen_tokens_per_s": args.max_new / gen if gen > 0 else 0.0,
            "n_repeats": args.repeats,
            **mem,
        }
        results.append(rec)
        log(f"  L={L:>5}: PPL={ppl:.4f} prefill={pf:.3f}s gen={gen:.3f}s "
            f"{rec['gen_tokens_per_s']:.2f} tok/s mem={list(mem.values())[0]:.2f}GB")

    payload = {
        "benchmark": "long_context",
        "benchmark_version": "2.0",
        "methodology_version": "fixed-target-v1 (same target positions across L; only history length varies)",
        "device": args.device,
        "dtype": str(dtype),
        "checkpoint": args.ckpt,
        "max_new_tokens": args.max_new,
        "repeats": args.repeats,
        "ppl_samples": args.ppl_samples,
        "profile": args.profile,
        "ppl_method": "fixed-target-v1 (same target positions across L; only history length varies)",
        "context_lengths": args.lengths,
        "config": cfg_dict(mcfg),
        **env_info(is_cuda),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": results,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    with open(out_log, "w") as f:
        f.write("\n".join(log_lines))
    log(f"\nSaved: {out_json}")

    # Cleanup: release model + tensors (frees GPU VRAM before the process exits).
    del model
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
            _od = _a.out or os.path.join(_ROOT, "experiment_results", "cpu", "long_context")
            os.makedirs(_od, exist_ok=True)
            with open(os.path.join(_od, "long_context_benchmark.error.log"), "w") as _f:
                _f.write(err)
        except Exception:
            pass
        raise
