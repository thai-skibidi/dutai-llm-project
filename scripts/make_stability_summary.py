"""Standalone DDP stability summary generator (CPU-only, no GPU, no re-run).

Rebuilds logs/ddp_stability_test/summary.json + SUMMARY.md from the EXISTING
stability.jsonl + the run log. Used when the in-run summary crashed after the
test data was already complete (2026-11-22: trailing blank JSONL line).

Read-only on all test artifacts (JSONL, checkpoint, run log); writes ONLY
summary.json and SUMMARY.md.

Usage (host or container, no GPU needed):
  python3 scripts/make_stability_summary.py
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
from datetime import datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(_ROOT, "logs", "ddp_stability_test")
JSONL = os.path.join(OUT_DIR, "stability.jsonl")
RUN_LOG = os.path.join(_ROOT, "logs", "ddp_stability_test_run.log")

WORLD = 2
LOCAL_BATCH = 8
SEQ_LEN = 1024
MEASURED_MINUTES_TARGET = 30


def parse_ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def main() -> None:
    # ---------- read JSONL (tolerant) ----------
    entries = []  # all entries in file order (warmup, measured, resume)
    bad_lines = 0
    with open(JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            entries.append(d)

    measured = [d for d in entries if d.get("phase") == "measured"]
    m_losses = [d["loss"] for d in measured]
    n = len(measured)
    if n == 0:
        print("FATAL: no measured entries in JSONL", file=sys.stderr)
        sys.exit(1)

    # TRUE step time = wall-clock spacing between consecutive entry timestamps.
    # (The JSONL field step_time_s is CPU kernel-launch time only: in
    # ddp_stability.py, dt is computed BEFORE loss.item() /
    # torch.cuda.synchronize(), so the async GPU tail is not included.)
    # Reference start: timestamp of the entry immediately before the first
    # measured one (last warmup entry).
    idx0 = entries.index(measured[0])
    ref_ts = parse_ts(entries[idx0 - 1]["ts"]) if idx0 > 0 else parse_ts(measured[0]["ts"])
    wall_times: list[float] = []
    prev = ref_ts
    for d in measured:
        cur = parse_ts(d["ts"])
        wall_times.append((cur - prev).total_seconds())
        prev = cur
    m_times = wall_times

    # wall-clock duration: last warmup ts -> end of last measured step
    duration_min = (parse_ts(measured[-1]["ts"]) - ref_ts).total_seconds() / 60

    tok_per_step = LOCAL_BATCH * WORLD * SEQ_LEN
    tps_global = (n * tok_per_step) / (duration_min * 60)
    tps_per_gpu = tps_global / WORLD

    # step time stats (wall-clock). NOTE: ts has 1s resolution, so per-step
    # spacing is quantized to 0/1s — the MEAN is exact (total/n), median/p95
    # are quantized approximations.
    mean_t = duration_min * 60 / len(m_times)
    srt = sorted(m_times)
    median_t = srt[len(srt) // 2] if len(srt) % 2 else (srt[len(srt)//2 - 1] + srt[len(srt)//2]) / 2
    p95_t = srt[min(len(srt) - 1, int(0.95 * len(srt)))]

    # CPU kernel-launch time only (the original step_time_s field) — informational
    cpu_launch = [d["step_time_s"] for d in measured]
    cpu_launch_mean = sum(cpu_launch) / len(cpu_launch)

    # drift: first 20 (excl. startup step) vs last 20
    drift = None
    tdrift = None
    if len(m_times) > 41:
        mf = sum(m_times[1:21]) / 20
        ml = sum(m_times[-20:]) / 20
        drift = ml / mf - 1.0
        tdrift = mf / ml - 1.0

    # telemetry from gpu_host entries (rank 0 sampled every 5 steps)
    util_samples: list[float] = []
    vram_host: dict[int, float] = {}
    mon_unavail = 0
    for d in measured:
        g = d.get("gpu_host")
        if not g:
            continue
        if g.get("monitoring_unavailable"):
            mon_unavail += 1
            continue
        util_samples.extend(g.get("util_pct", []))
        for k, v in (g.get("vram_used_gb") or {}).items():
            vram_host[int(k)] = max(vram_host.get(int(k), 0.0), v)

    # per-rank (torch) VRAM peak from JSONL
    vram_torch_peak = max(d["vram_peak_gb"] for d in measured)
    ram_peak = max(d["ram_gb"] for d in measured if d.get("ram_gb", -1) > 0)

    # ---------- parse run log (checkpoint / val / resume / errors) ----------
    ckpt_saved = False
    val_loss_50 = None
    resume_result = None
    errors: list[str] = []
    if os.path.exists(RUN_LOG):
        with open(RUN_LOG) as f:
            log = f.read()
        m = re.search(r"checkpoint saved: (\S+) \(step (\d+)\)", log)
        if m:
            ckpt_saved = True
        m = re.search(r"validation loss @50%: ([\d.]+) \(ppl ([\d.]+)\)", log)
        if m:
            val_loss_50 = float(m.group(1))
        m = re.search(r"resume check: (\{.*\})", log)
        if m:
            try:
                resume_result = ast.literal_eval(m.group(1))
            except Exception:
                pass
        for pat in (r"STOPPING: (.+)", r"step \d+: non-finite .+"):
            errors.extend(re.findall(pat, log))
        # exclude the summary-parser crash from "errors" (known, fixed)
        errors = [e for e in errors if "JSONDecodeError" not in e]
    else:
        print("WARNING: run log not found; checkpoint/val/resume fields from JSONL only")

    both_gpus = (
        vram_host.get(0, 0) > 1.0 and vram_host.get(1, 0) > 1.0
        and len(util_samples) > 0
    )

    summary = {
        "world": WORLD, "local_batch": LOCAL_BATCH,
        "global_batch": LOCAL_BATCH * WORLD, "seq_len": SEQ_LEN,
        "precision": "bf16", "measured_minutes_target": MEASURED_MINUTES_TARGET,
        "measured_minutes_actual": round(duration_min, 2),
        "measured_steps": n,
        "tokens_processed": n * tok_per_step,
        "tokens_per_s_global": round(tps_global, 1),
        "tokens_per_s_per_gpu": round(tps_per_gpu, 1),
        "step_time_mean_s": round(mean_t, 4),
        "step_time_median_s": round(median_t, 4),
        "step_time_p95_s": round(p95_t, 4),
        "step_time_note": "wall-clock (ts spacing); JSONL step_time_s = CPU launch only",
        "cpu_launch_mean_s": round(cpu_launch_mean, 4),
        "loss_first": m_losses[0],
        "loss_last": m_losses[-1],
        "loss_finite_all": all(math.isfinite(x) for x in m_losses),
        "vram_peak_per_gpu_gb": {
            "rank0_torch": vram_torch_peak,
            "host_rocm_smi": {str(k): round(v, 2) for k, v in sorted(vram_host.items())},
        },
        "ram_peak_gb": round(ram_peak, 2) if ram_peak > 0 else None,
        "gpu_util_mean_pct": round(sum(util_samples) / len(util_samples), 1) if util_samples else None,
        "monitoring_unavailable_samples": mon_unavail,
        "jsonl_bad_lines": bad_lines,
        "step_time_drift_pct": round(drift, 4) if drift is not None else None,
        "throughput_drift_pct": round(tdrift, 4) if tdrift is not None else None,
        "checkpoint_saved": ckpt_saved,
        "validation_loss_50pct": val_loss_50,
        "resume": resume_result,
        "errors": errors,
        "both_gpus_participated": both_gpus,
        "note": "regenerated by make_stability_summary.py from existing JSONL + run log "
               "(in-run summary crashed on trailing blank line; test data complete)",
    }

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    L = ["# DDP Stability Test — Summary (regenerated)", ""]
    L.append(f"- World: {WORLD} | local batch {LOCAL_BATCH} | global batch {LOCAL_BATCH * WORLD} | seq {SEQ_LEN} | bf16")
    L.append(f"- Measured: {n} steps over {duration_min:.1f} min (target {MEASURED_MINUTES_TARGET})")
    L.append(f"- **Throughput: {tps_global:.0f} tok/s global = {tps_per_gpu:.0f} tok/s/GPU**")
    L.append(f"- Step time (wall-clock): mean {mean_t:.4f}s | median {median_t:.4f}s | p95 {p95_t:.4f}s "
             f"(CPU launch only: {cpu_launch_mean:.4f}s)")
    L.append(f"- Loss: {m_losses[0]:.3f} → {m_losses[-1]:.3f} (all finite: {summary['loss_finite_all']})")
    L.append(f"- VRAM peak: torch(rank0) {vram_torch_peak} GB | host {summary['vram_peak_per_gpu_gb']['host_rocm_smi']}")
    L.append(f"- RAM peak: {summary['ram_peak_gb']} GB | GPU util mean: {summary['gpu_util_mean_pct']}%")
    L.append(f"- Drift: step_time {summary['step_time_drift_pct']} | throughput {summary['throughput_drift_pct']}")
    L.append(f"- Checkpoint saved: {ckpt_saved} | val loss @50%: {val_loss_50}")
    L.append(f"- Resume: {resume_result}")
    L.append(f"- Errors: {errors if errors else 'none'}")
    L.append(f"- monitoring_unavailable samples: {mon_unavail} | bad JSONL lines skipped: {bad_lines}")
    L.append(f"- Both dGPUs participated: {both_gpus}")
    with open(os.path.join(OUT_DIR, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"\nSUMMARY saved: {os.path.join(OUT_DIR, 'SUMMARY.md')}")


if __name__ == "__main__":
    main()
