#!/usr/bin/env python3
"""KV Cache ON/OFF benchmark — device-aware (CPU now, GPU later).

Measures, for each context length L in {128, 512, 1024, 2048} and each mode
(KV cache ON / OFF), with the SAME checkpoint, model, tokenizer, input tokens,
batch size, output length, dtype and decoding strategy:

  - TTFT  : time from start of prompt processing to the first generated token
            (INCLUDES the prefill forward pass).
  - TPOT  : mean time to generate one subsequent token (decode only, after the
            first token).
  - prefill_time, decode_time, total_generation_time
  - generation tokens/second = n_new_tokens / total_generation_time
  - memory: peak RSS (CPU) or peak allocated/reserved VRAM (GPU)

KV cache ON  : prefill the prompt once, then decode using the KV cache
               (only the new token's K/V is computed per step).
KV cache OFF : every step recomputes attention over the full prefix (no cache).

The two modes use the model's actual code paths:
  - ON  -> inference path (kv_cache not None, explicit causal-mask matmul).
  - OFF -> no-cache path (kv_cache None; EFFICIENT_ATTENTION on GPU, math on CPU).

CPU config (this run): batch=1, max_new=8 (reduced from 16 for CPU time),
1 warmup (not timed) + 1 timed repeat (reduced for CPU time). Greedy decoding.
GPU config (later):    batch=1, max_new=16, warmup + 3 timed repeats,
torch.cuda.synchronize() around every timed region, peak VRAM via
torch.cuda.max_memory_allocated / max_memory_reserved.

NO GPU is used when --device cpu.
"""
import argparse
import csv
import json
import os
import resource
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from src.config import load_config
from src.model.model import MiniLLM
from src.kv_cache import KVCache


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
        # ROCm builds expose the HIP version; CUDA builds expose 'cuda'.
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


class Timer:
    """Timing helper that syncs the device before/after each region."""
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


def build_prompt(tok, L, seed=42):
    """Deterministic, realistic prompt of exactly L tokens from the val corpus."""
    import random
    rng = random.Random(seed)
    path = os.path.join(_ROOT, "data/corpus/val.txt")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read(200000)
    ids = tok.encode(text, add_special_tokens=False).ids
    # Take a deterministic slice of length L (wrap if needed)
    if len(ids) < L:
        ids = (ids * ((L // len(ids)) + 1))[:L]
    start = rng.randrange(0, max(1, len(ids) - L))
    return torch.tensor([ids[start:start + L]])


def generate_timed(model, cfg, prompt, max_new, use_cache, device, dtype, timer):
    """Run a timed greedy generation, returning per-phase timings and tokens.

    Mirrors InferenceEngine.generate but exposes prefill/decode timing.
    """
    L = prompt.shape[1]
    if use_cache:
        caches = [KVCache(1, cfg.n_kv_heads, cfg.head_dim, L + max_new, device, dtype)
                  for _ in range(cfg.n_layers)]
    else:
        caches = None

    # Prefill (includes first forward) -> first token
    def prefill():
        if use_cache:
            logits, _ = model(prompt, kv_cache=caches, start_pos=0)
        else:
            logits, _ = model(prompt)
        return logits[:, -1, :].argmax().view(1)
    first_id, ttft = timer.region(prefill)

    # Decode steps
    generated = [first_id.item()]
    decode_times = []
    for step in range(max_new - 1):
        last = generated[-1]
        def decode(s=step, last=last):
            if use_cache:
                pos = L + s
                tok_in = first_id.unsqueeze(0) if s == 0 else torch.tensor([[last]], device=device)
                lg, _ = model(tok_in, kv_cache=caches, start_pos=pos)
            else:
                # Recompute attention over the full prefix (prompt + all generated so far)
                full = torch.cat([prompt] + [torch.tensor([[g]], device=device) for g in generated], dim=1)
                lg, _ = model(full)
            return lg[:, -1, :].argmax().view(1)
        next_id, dt = timer.region(decode)
        generated.append(next_id.item())
        decode_times.append(dt)

    total = ttft + sum(decode_times)
    tpot = (sum(decode_times) / len(decode_times)) if decode_times else 0.0
    return {
        "ttft_s": ttft,
        "tpot_s": tpot,
        "prefill_time_s": ttft,
        "decode_time_s": sum(decode_times),
        "total_generation_time_s": total,
        "n_new_tokens": max_new,
        "gen_tokens_per_s": max_new / total if total > 0 else 0.0,
        "generated": generated,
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
    ap.add_argument("--ckpt", default=os.path.join(_ROOT, "checkpoints/dense_129m_lc4096_final.pt"))
    ap.add_argument("--config", default="config/dense_129m_lc4096.yaml")
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024, 2048])
    ap.add_argument("--max-new", type=int, default=None,
                    help="override max new tokens (default: 8 cpu / 16 cuda)")
    ap.add_argument("--repeats", type=int, default=None,
                    help="timed repeats (default: 1 cpu / 3 cuda)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-id", default=None,
                    help="run identifier for the output filename (default: timestamp); "
                         "prevents overwriting prior results")
    ap.add_argument("--backends", nargs="+", default=["manual", "sdpa"],
                    choices=["manual", "sdpa"],
                    help="attention backends to benchmark (default: both, for the 2x2 matrix)")
    args = ap.parse_args()

    is_cuda = args.device == "cuda"
    if is_cuda and not torch.cuda.is_available():
        print("ERROR: --device cuda but CUDA is not available.")
        sys.exit(2)
    device = torch.device(args.device)
    max_new = args.max_new or (16 if is_cuda else 8)
    repeats = args.repeats or (3 if is_cuda else 1)
    dtype = torch.float32  # CPU default; on CUDA the model is converted to BF16
    # below (model.bfloat16()) and the KV cache + inference follow that dtype.
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    # Resolve and create the output directory BEFORE the run-ID collision check
    # (the check inspects existing files inside out_dir).
    out_dir = args.out or os.path.join(_ROOT, "experiment_results", "cpu", "kv_cache")
    os.makedirs(out_dir, exist_ok=True)
    # Output safety: never overwrite an existing result. If ANY of the
    # .json/.csv/.log files for this run ID already exists, append a suffix
    # to the run ID until all three are free.
    run_id = unique_run_id(out_dir, "kv_cache_benchmark_", run_id)

    # Argument validation
    if any(L <= 0 for L in args.lengths):
        print("ERROR: --lengths must be positive integers.")
        sys.exit(2)
    if max_new <= 0:
        print("ERROR: --max-new must be a positive integer.")
        sys.exit(2)
    if repeats <= 0:
        print("ERROR: --repeats must be a positive integer.")
        sys.exit(2)

    out_json = os.path.join(out_dir, f"kv_cache_benchmark_{run_id}.json")
    out_csv = os.path.join(out_dir, f"kv_cache_benchmark_{run_id}.csv")
    out_log = os.path.join(out_dir, f"kv_cache_benchmark_{run_id}.log")

    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== KV Cache ON/OFF Benchmark ===")
    log(f"Device: {args.device} | max_new={max_new} | repeats={repeats}")
    log(f"Checkpoint: {args.ckpt}")
    log(f"Start: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")

    # Load model
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "model_cfg" in ck:
        mcfg = ck["model_cfg"]
    else:
        mcfg, _ = load_config(args.config)
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    if is_cuda:
        model.bfloat16()
        dtype = torch.bfloat16
    else:
        model.float()
    model.to(device)
    model.eval()
    del ck
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    log(f"Dtype (final, used for model + KV cache + inference): {dtype}")

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(_ROOT, "data/tokenizer/tokenizer.json"))
    timer = Timer(device)

    log(f"Model: d_model={mcfg.d_model}, n_layers={mcfg.n_layers}, n_heads={mcfg.n_heads}, "
        f"n_kv_heads={mcfg.n_kv_heads}, head_dim={mcfg.head_dim}, max_context={mcfg.max_context}, "
        f"rope_ext_factor={mcfg.rope_ext_factor}")
    log(f"Peak RSS after load: {peak_rss_gb():.2f} GB")

    results = []
    for L in args.lengths:
        prompt = build_prompt(tok, L).to(device)
        assert prompt.shape[1] == L, f"prompt length {prompt.shape[1]} != {L}"
        for backend in args.backends:
            # Set the attention backend for this configuration (2x2 matrix:
            # backend x cache). Both ON and OFF use the SAME backend, so the
            # only difference between ON and OFF is the KV-cache reuse.
            model.set_attention_backend(backend)
            for use_cache in [True, False]:
                # Reset peak memory before each configuration (no cross-contamination).
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats()
                # Warmup (not timed)
                with torch.no_grad():
                    _ = generate_timed(model, mcfg, prompt, max_new, use_cache, device, dtype, timer)
                # Timed repeats
                runs = []
                for r in range(repeats):
                    with torch.no_grad():
                        res = generate_timed(model, mcfg, prompt, max_new, use_cache, device, dtype, timer)
                    runs.append(res)
                # Aggregate
                n = len(runs)
                ttft = sum(r["ttft_s"] for r in runs) / n
                tpot = sum(r["tpot_s"] for r in runs) / n
                total = sum(r["total_generation_time_s"] for r in runs) / n
                toks = sum(r["gen_tokens_per_s"] for r in runs) / n
                # Consistency: all repeats must generate identical tokens (greedy)
                gens = [tuple(r["generated"]) for r in runs]
                consistent = all(g == gens[0] for g in gens)
                # Memory (per-configuration peak, reset above)
                if is_cuda:
                    mem = {
                        "peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                        "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                    }
                else:
                    mem = {"peak_rss_gb": peak_rss_gb()}
                rec = {
                    "context_length": L,
                    "attention_backend": backend,
                    "kv_cache": "ON" if use_cache else "OFF",
                    "ttft_s": ttft,
                    "tpot_s": tpot,
                    "prefill_time_s": ttft,
                    "decode_time_s": sum(r["decode_time_s"] for r in runs) / n,
                    "total_generation_time_s": total,
                    "n_new_tokens": max_new,
                    "gen_tokens_per_s": toks,
                    "n_repeats": n,
                    "greedy_consistent": consistent,
                    "sample_generated": gens[0][:8],
                    **mem,
                }
                results.append(rec)
                log(f"  L={L:>5} backend={backend:>6} cache={rec['kv_cache']:>3}: "
                    f"TTFT={ttft:.3f}s TPOT={tpot:.4f}s {toks:.2f} tok/s consistent={consistent}")

    # Save JSON
    payload = {
        "benchmark": "kv_cache_on_off",
        "benchmark_version": "3.0",
        "methodology_version": ("2x2-matrix-v1 (attention_backend x kv_cache; each ON/OFF pair "
                               "uses the SAME backend; per-config peak VRAM reset)"),
        "backends": args.backends,
        "device": args.device,
        "dtype": str(dtype),
        "checkpoint": args.ckpt,
        "max_new_tokens": max_new,
        "repeats": repeats,
        "warmup": 1,
        "decoding": "greedy",
        "context_lengths": args.lengths,
        "config": cfg_dict(mcfg),
        **env_info(is_cuda),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": results,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    # Save CSV
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    with open(out_log, "w") as f:
        f.write("\n".join(log_lines))

    # Summary table
    log("\n=== SUMMARY TABLE ===")
    log(f"{'L':>6} {'cache':>5} {'TTFT(s)':>9} {'TPOT(s)':>9} {'total(s)':>9} {'tok/s':>8} {'consistent':>10}")
    for r in results:
        log(f"{r['context_length']:>6} {r['kv_cache']:>5} {r['ttft_s']:>9.3f} {r['tpot_s']:>9.4f} "
            f"{r['total_generation_time_s']:>9.3f} {r['gen_tokens_per_s']:>8.2f} {str(r['greedy_consistent']):>10}")
    log(f"\nSaved: {out_json}")
    log(f"Saved: {out_csv}")
    log(f"Saved: {out_log}")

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
        # Best-effort: write the error log into the output directory.
        try:
            import argparse as _ap
            _p = _ap.ArgumentParser(add_help=False)
            _p.add_argument("--out", default=None)
            _a, _ = _p.parse_known_args()
            _od = _a.out or os.path.join(_ROOT, "experiment_results", "cpu", "kv_cache")
            os.makedirs(_od, exist_ok=True)
            with open(os.path.join(_od, "kv_cache_benchmark.error.log"), "w") as _f:
                _f.write(err)
        except Exception:
            pass
        raise
