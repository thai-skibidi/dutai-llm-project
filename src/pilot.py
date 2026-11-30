"""Pilot training — measures ACTUAL training speed on this machine.

Modes:
  smoke     : init model, 1 batch, forward, loss, backward, optimizer step,
              finiteness checks, VRAM/RAM report.
  warmup    : N steps (default 100) to burn in caches/compilation; timing discarded.
  benchmark : N steps (default 300); records per-step time (median, p95),
              tokens/s, VRAM peak, RAM, GPU utilization, loss.
  soak      : run for T minutes (default 45); monitors OOM, NaN, RAM drift,
              speed drift, dataloader errors.

All modes write a JSON report to --report.

Usage:
  python3 src/pilot.py --config config/dense.yaml --mode smoke
  python3 src/pilot.py --config config/dense.yaml --mode benchmark --steps 300
  python3 src/pilot.py --config config/dense.yaml --mode soak --minutes 45
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

# Bootstrap: works both as `python3 src/pilot.py` and `python3 -m src.pilot`
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import TrainConfig, lr_at, load_config
from src.data.dataset import MMapTextDataset, make_dataloader
from src.model.model import MiniLLM

DTYPE_MAP = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def get_ram_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def gpu_sample() -> dict:
    """Host-level GPU sampling via rocm-smi: utilization % + VRAM used, all GPUs.

    NOTE: rocm-smi lines have TWO colons ("GPU[0] : GPU use (%): 4"), so the
    value is the LAST colon-separated field. Empty results are flagged with
    monitoring_unavailable + reason (never treated as valid data).
    """
    try:
        out = subprocess.run(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram"],
            capture_output=True, text=True, timeout=30,
        ).stdout
        util: list[int] = []
        used: dict[int, float] = {}
        cur = None
        for line in out.splitlines():
            if "GPU use" in line:
                util.append(int(line.split(":")[-1].strip().split("%")[0]))
            elif "GPU[" in line and "Total Memory" in line and "Used" not in line:
                cur = int(line.split("GPU[")[1].split("]")[0])
            elif cur is not None and "Used Memory" in line:
                used[cur] = int(line.split(":")[-1].strip()) / 1e9
                cur = None
        if not util and not used:
            return {
                "util_pct": [], "vram_used_gb": {},
                "monitoring_unavailable": True,
                "reason": f"rocm-smi returned no parseable data (stdout_len={len(out)})",
            }
        return {"util_pct": util, "vram_used_gb": used}
    except Exception as e:
        return {
            "util_pct": [], "vram_used_gb": {},
            "monitoring_unavailable": True,
            "reason": f"{type(e).__name__}: {str(e)[:150]}",
        }


def build(model_cfg, tcfg, device):
    torch.manual_seed(42)
    model = MiniLLM(model_cfg)
    model.to(device)
    model.grad_checkpointing = tcfg.grad_checkpointing
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, betas=(tcfg.beta1, tcfg.beta2), weight_decay=tcfg.weight_decay
    )
    train_ds = MMapTextDataset(tcfg.train_bin, tcfg.seq_len)
    train_dl = make_dataloader(train_ds, tcfg.batch_size, shuffle=True, seed=42)
    return model, opt, train_dl


def run_step(model, opt, tcfg, batch, step, device, use_amp, dtype, scaler):
    input_ids, targets = batch
    input_ids = input_ids.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    opt.zero_grad(set_to_none=True)
    for _ in range(tcfg.grad_accum_steps):
        V = model.cfg.vocab_size
        # Causal next-token alignment: the dataset already returns targets
        # shifted by 1 (targets[t] = token t+1), so logits[t] (t=0..S-1)
        # predicts targets[t]. Use the FULL logits — no [:, :-1].
        if use_amp:
            with torch.autocast("cuda", dtype=dtype):
                logits, aux = model(input_ids, track_stats=False)
                assert logits.shape[:2] == targets.shape, (
                    f"shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}"
                )
                loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
            loss = loss / tcfg.grad_accum_steps
            scaler.scale(loss).backward()
        else:
            logits, aux = model(input_ids, track_stats=False)
            assert logits.shape[:2] == targets.shape, (
                f"shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}"
            )
            loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
            loss = loss / tcfg.grad_accum_steps
            loss.backward()
        if use_amp:
            scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
    for g in opt.param_groups:
        g["lr"] = lr_at(step, tcfg)
    if use_amp:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    return loss.item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["smoke", "warmup", "benchmark", "soak"], required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--minutes", type=int, default=45)
    ap.add_argument("--report", default=None)
    ap.add_argument("--precision", default=None, choices=["fp32", "bf16", "fp16"], help="override config precision")
    args = ap.parse_args()

    model_cfg, tcfg = load_config(args.config)
    if args.precision:
        tcfg.precision = args.precision
    if args.report is None:
        cfgname = os.path.basename(args.config).replace(".yaml", "")
        args.report = f"results/benchmark/pilot_{cfgname}_{args.mode}_{tcfg.precision}.json"
    device = torch.device("cuda:0")
    report = {
        "mode": args.mode,
        "config": args.config,
        "model": {
            "d_model": model_cfg.d_model,
            "n_layers": model_cfg.n_layers,
            "n_heads": model_cfg.n_heads,
            "n_kv_heads": model_cfg.n_kv_heads,
            "n_experts": model_cfg.n_experts,
            "precision": tcfg.precision,
            "seq_len": tcfg.seq_len,
            "batch_size": tcfg.batch_size,
            "grad_accum": tcfg.grad_accum_steps,
            "grad_checkpointing": tcfg.grad_checkpointing,
        },
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "vram_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
        },
    }
    total_p, active_p = model_cfg.count_params()
    report["model"]["params_total_m"] = total_p / 1e6
    report["model"]["params_active_m"] = active_p / 1e6

    model, opt, train_dl = build(model_cfg, tcfg, device)
    dtype = DTYPE_MAP[tcfg.precision]
    use_amp = tcfg.precision in ("bf16", "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=(tcfg.precision == "fp16"))
    model.train()

    it = iter(train_dl)

    def next_batch():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(train_dl)
            return next(it)

    step = 0
    step_times = []
    losses = []
    t_start = time.time()
    ram_samples = []
    util_samples = []
    vram_host_samples: list[dict] = []
    errors = []
    phase = args.mode  # "warmup" / "measured" in benchmark mode

    # per-step JSONL log
    cfgname = os.path.basename(args.config).replace(".yaml", "")
    os.makedirs("results/benchmark", exist_ok=True)
    jsonl_path = f"results/benchmark/pilot_{cfgname}_{args.mode}_{tcfg.precision}.jsonl"
    jsonl = open(jsonl_path, "a")
    import atexit
    atexit.register(jsonl.close)

    def log_step(extra: dict) -> None:
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "step": step,
            "phase": phase,
            "step_time_s": round(step_times[-1], 4) if step_times else None,
            "loss": losses[-1] if losses else None,
            "vram_peak_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
            "ram_gb": round(ram_samples[-1], 3) if ram_samples else None,
        }
        entry.update(extra)
        jsonl.write(json.dumps(entry) + "\n")
        jsonl.flush()

    def one_step():
        nonlocal step
        t0 = time.time()
        batch = next_batch()
        loss = run_step(model, opt, tcfg, batch, step, device, use_amp, dtype, scaler)
        dt = time.time() - t0
        step += 1
        step_times.append(dt)
        losses.append(loss)
        ram_samples.append(get_ram_gb())
        g = gpu_sample() if step % 5 == 0 else None
        if g:
            util_samples.extend(g["util_pct"])
            if g["vram_used_gb"]:
                vram_host_samples.append(g["vram_used_gb"])
        # finiteness checks
        if not math.isfinite(loss):
            errors.append(f"step {step}: non-finite loss {loss}")
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    errors.append(f"step {step}: non-finite grad in {name}")
                    break
        torch.cuda.synchronize()
        log_step({"gpu_host": g} if g else {})
        return loss

    if args.mode == "smoke":
        t0 = time.time()
        loss = one_step()
        dt = time.time() - t0
        torch.cuda.synchronize()
        report["smoke"] = {
            "loss": loss,
            "loss_finite": math.isfinite(loss),
            "step_time_s": dt,
            "vram_peak_gb": torch.cuda.max_memory_allocated(device) / 1e9,
            "vram_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
            "ram_gb": get_ram_gb(),
            "errors": errors,
        }
        ok = math.isfinite(loss) and not errors
        report["ok"] = ok
        print(json.dumps(report, indent=2))

    if args.mode == "warmup":
        for _ in range(args.steps):
            try:
                one_step()
            except Exception as e:
                errors.append(f"warmup step {step}: {e}")
                break
        report["warmup"] = {"steps": step, "errors": errors}
        report["ok"] = not errors
        print(json.dumps(report, indent=2))

    if args.mode == "benchmark":
        # 50 internal warmup steps (logged with phase="warmup", NOT counted
        # in the measured throughput); then args.steps measured steps.
        phase = "warmup"
        for _ in range(min(50, args.steps)):
            one_step()
        phase = "measured"
        step_times = []
        losses = []
        ram_samples = []
        util_samples = []
        t_bench = time.time()
        for _ in range(args.steps):
            try:
                one_step()
            except torch.cuda.OutOfMemoryError as e:
                errors.append(f"bench step {step}: OOM: {str(e)[:200]}")
                break
            except Exception as e:
                errors.append(f"bench step {step}: {e}")
                break
        dt_total = time.time() - t_bench
        n = len(step_times)
        tok_per_step = tcfg.batch_size * tcfg.grad_accum_steps * tcfg.seq_len
        st = np.array(step_times)
        report["benchmark"] = {
            "warmup_steps_internal": min(50, args.steps),
            "measured_steps": n,
            "steps": n,
            "tokens_processed": n * tok_per_step,
            "tokens_per_s": (n * tok_per_step) / dt_total if dt_total > 0 else 0,
            "step_time_mean_s": st.mean() if n else None,
            "step_time_median_s": float(np.median(st)) if n else None,
            "step_time_p95_s": float(np.percentile(st, 95)) if n else None,
            "step_time_min_s": st.min() if n else None,
            "step_time_max_s": st.max() if n else None,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_finite_all": all(math.isfinite(x) for x in losses),
            "vram_peak_gb": torch.cuda.max_memory_allocated(device) / 1e9,
            "vram_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
            "vram_host_peak_gb": {
                g: max((s.get(g, 0.0) for s in vram_host_samples), default=0.0)
                for g in sorted({k for s in vram_host_samples for k in s})
            } if vram_host_samples else None,
            "ram_peak_gb": max(ram_samples) if ram_samples else None,
            "gpu_util_mean_pct": float(np.mean(util_samples)) if util_samples else None,
            "errors": errors,
        }
        report["ok"] = not errors
        print(json.dumps(report, indent=2))

    if args.mode == "soak":
        t_end = time.time() + args.minutes * 60
        while time.time() < t_end:
            try:
                one_step()
            except torch.cuda.OutOfMemoryError as e:
                errors.append(f"step {step}: OOM: {str(e)[:200]}")
                break
            except Exception as e:
                errors.append(f"step {step}: {e}")
                break
            if step % 25 == 0:
                torch.cuda.empty_cache()
        st = np.array(step_times)
        report["soak"] = {
            "steps": step,
            "duration_min": (time.time() - t_start) / 60,
            "tokens_processed": step * tcfg.batch_size * tcfg.grad_accum_steps * tcfg.seq_len,
            "tokens_per_s": (step * tcfg.batch_size * tcfg.grad_accum_steps * tcfg.seq_len) / (time.time() - t_start) if step else 0,
            "step_time_median_s": float(np.median(st)) if len(st) else None,
            "step_time_p95_s": float(np.percentile(st, 95)) if len(st) else None,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_finite_all": all(math.isfinite(x) for x in losses),
            "vram_peak_gb": torch.cuda.max_memory_allocated(device) / 1e9,
            "vram_host_peak_gb": {
                g: max((s.get(g, 0.0) for s in vram_host_samples), default=0.0)
                for g in sorted({k for s in vram_host_samples for k in s})
            } if vram_host_samples else None,
            "ram_peak_gb": max(ram_samples) if ram_samples else None,
            "ram_first_gb": ram_samples[0] if ram_samples else None,
            "ram_last_gb": ram_samples[-1] if ram_samples else None,
            "gpu_util_mean_pct": float(np.mean(util_samples)) if util_samples else None,
            # Drift metrics (clearly defined, startup step 1 excluded):
            #  step_time_drift_pct:    (mean last 20 steps / mean first 20 steps) - 1
            #                          negative = steps getting FASTER
            #  throughput_drift_pct:   (mean first 20 steps / mean last 20 steps) - 1
            #                          positive = throughput increasing
            "step_time_drift_pct": None,
            "throughput_drift_pct": None,
            "errors": errors,
        }
        if len(step_times) > 41:
            first20 = step_times[1:21]   # exclude step 1 (startup)
            last20 = step_times[-20:]
            m_first = float(np.mean(first20))
            m_last = float(np.mean(last20))
            report["soak"]["step_time_drift_pct"] = m_last / m_first - 1.0
            report["soak"]["throughput_drift_pct"] = m_first / m_last - 1.0
        report["ok"] = not errors
        print(json.dumps(report, indent=2))

    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
        print(f"report saved: {args.report}")


if __name__ == "__main__":
    main()
