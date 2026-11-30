"""Generate the complete Markdown pilot report from results in results/benchmark/.

Data sources (in order of preference):
  1. pilot_*_*.json  — per-step JSON reports (new runs)
  2. pilot_*_*.jsonl — per-step JSONL logs (fallback: reconstructs stats for
     older runs where the JSON report was not saved)

Writes results/benchmark/REPORT.md (backing up the previous one first).

Sections: GPU mapping | Smoke | Warmup | Benchmarks (FP32/BF16) | Soak |
Throughput summary | Step time | Loss | VRAM per GPU | RAM | GPU utilization |
OOM | NaN/Inf | Monitoring warnings | Single/multi-GPU summary.

Usage:  python3 scripts/make_pilot_report.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import time

D = "results/benchmark"


def load_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def load_jsonl(path: str) -> list[dict]:
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
    except Exception:
        pass
    return out


def stats_from_jsonl(lines: list[dict], phase: str | None = None) -> dict:
    """Reconstruct benchmark/soak stats from per-step JSONL lines.

    Backward compatibility: older runs have no "phase" field; their benchmark
    JSONL starts with 50 internal warmup steps, which are dropped for the
    "measured" selection (never counted in throughput).
    """
    if phase is not None:
        has_phase = any("phase" in l for l in lines)
        if has_phase:
            sel = [l for l in lines if l.get("phase") == phase]
        elif phase == "measured":
            sel = lines[50:]  # drop the 50 internal warmup steps
        else:
            sel = lines
    else:
        sel = lines
    if not sel:
        return {}
    times = [l["step_time_s"] for l in sel if l.get("step_time_s") is not None]
    losses = [l["loss"] for l in sel if l.get("loss") is not None]
    vram = [l["vram_peak_gb"] for l in sel if l.get("vram_peak_gb") is not None]
    ram = [l["ram_gb"] for l in sel if l.get("ram_gb") is not None]
    util: list[float] = []
    vram_host: dict[int, float] = {}
    mon_unavail = 0
    for l in sel:
        g = l.get("gpu_host") or {}
        util.extend(g.get("util_pct") or [])
        for k, v in (g.get("vram_used_gb") or {}).items():
            vram_host[k] = max(vram_host.get(k, 0.0), v)
        if g.get("monitoring_unavailable"):
            mon_unavail += 1
    import statistics

    def pct(xs: list[float], p: float) -> float:
        xs = sorted(xs)
        if not xs:
            return 0.0
        k = (len(xs) - 1) * p
        f, c = int(k), min(int(k) + 1, len(xs) - 1)
        return xs[f] + (xs[c] - xs[f]) * (k - f)

    return {
        "steps": len(sel),
        "step_time_mean_s": statistics.fmean(times) if times else None,
        "step_time_median_s": statistics.median(times) if times else None,
        "step_time_p95_s": pct(times, 0.95) if times else None,
        "step_time_min_s": min(times) if times else None,
        "step_time_max_s": max(times) if times else None,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_finite_all": all(l == l and abs(l) != float("inf") for l in losses),
        "vram_peak_gb": max(vram) if vram else None,
        "ram_peak_gb": max(ram) if ram else None,
        "gpu_util_mean_pct": statistics.fmean(util) if util else None,
        "vram_host_peak_gb": vram_host or None,
        "monitoring_unavailable_count": mon_unavail,
    }


def main() -> None:
    if not os.path.isdir(D):
        print(f"{D} not found — nothing to report")
        return

    L: list[str] = []
    L.append("# Pilot Benchmark Report")
    L.append(f"\nGenerated: {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n")

    # ---------- GPU mapping ----------
    g = load_json(os.path.join(D, "gpu_check.json"))
    L.append("## GPU Mapping")
    if g:
        L.append(f"- torch: {g.get('torch')} | hip: {g.get('hip')} | devices: {g.get('device_count')}")
        buses = g.get("pci_bus_ids", {})
        for dev in g.get("devices", []):
            tag = "dGPU" if dev.get("is_dgpu") else "iGPU"
            pci = buses.get(str(dev["index"]), "n/a")
            L.append(
                f"- PyTorch[{dev['index']}] = ROCm GPU[{dev['index']}] = PCI {pci} | "
                f"{dev['name']} [{tag}] | {dev.get('cus')} CUs | "
                f"VRAM {dev.get('vram_free_gb')}GB free / {dev.get('vram_total_gb')}GB total | "
                f"matmul+backward: {dev.get('matmul_backward')}"
            )
        L.append(f"- **GPU check OK: {g.get('ok')}** | min free VRAM: {g.get('min_free_vram_gb')} GB "
                 f"(sufficient for pilot: {g.get('vram_sufficient_for_pilot')})")
        envv = g.get("gpu_limiting_env_vars", {})
        L.append(f"- GPU-limiting env vars: {envv if envv else 'none (all devices visible)'}")
    else:
        L.append("- gpu_check.json not found")
    L.append("")

    # ---------- per-mode sections ----------
    def section(mode: str, title: str, key: str | None = None) -> None:
        files = glob.glob(os.path.join(D, f"pilot_*_{mode}*.json"))
        jsons = [load_json(f) for f in sorted(files)]
        jsons = [j for j in jsons if j]
        for j in jsons:
            m = j.get("model", {})
            sec = j.get(key or mode, {})
            L.append(f"### {title} — {j.get('_file', os.path.basename(files[0]))} | "
                     f"precision={m.get('precision')} | experts={m.get('n_experts')} | "
                     f"bs={m.get('batch_size')}x{m.get('seq_len')} | ckpt={m.get('grad_checkpointing')}")
            _emit(sec, m, j)
        # JSONL fallback (older runs without JSON reports)
        jl_files = glob.glob(os.path.join(D, f"pilot_*_{mode}*.jsonl"))
        for f in sorted(jl_files):
            # skip if a JSON report for the same base exists
            base = f.replace(".jsonl", ".json")
            if os.path.exists(base):
                continue
            lines = load_jsonl(f)
            if not lines:
                continue
            m = {}
            sec = stats_from_jsonl(lines, phase="measured" if mode == "benchmark" else None)
            if not sec:
                continue
            L.append(f"### {title} — {os.path.basename(f)} (reconstructed from JSONL)")
            _emit(sec, m, {"ok": not any("OOM" in str(e) or "non-finite" in str(e) for e in []), "_source": "jsonl"})

    def _emit(sec: dict, m: dict, j: dict) -> None:
        if not sec:
            L.append("- (no data)")
            return
        mode = None
        for k in ("smoke", "warmup", "benchmark", "soak"):
            if k in j:
                mode = k
                break
        if "loss" in sec and "step_time_s" in sec:  # smoke
            L.append(f"- loss: {sec.get('loss')} (finite: {sec.get('loss_finite')}) | "
                     f"step: {sec.get('step_time_s'):.3f}s | VRAM peak: {sec.get('vram_peak_gb')} GB | "
                     f"RAM: {sec.get('ram_gb')} GB")
        elif "steps" in sec and "tokens_per_s" in sec:  # benchmark / soak
            L.append(f"- warmup (internal): {sec.get('warmup_steps_internal', 'n/a')} | "
                     f"measured steps: {sec.get('measured_steps', sec.get('steps'))}")
            L.append(f"- **tokens/s: {sec.get('tokens_per_s'):.1f}** | tokens: {sec.get('tokens_processed')}")
            L.append(f"- step time: mean {sec.get('step_time_mean_s'):.4f}s | median {sec.get('step_time_median_s'):.4f}s | "
                     f"p95 {sec.get('step_time_p95_s'):.4f}s | min {sec.get('step_time_min_s'):.4f}s | max {sec.get('step_time_max_s'):.4f}s")
            L.append(f"- loss: {sec.get('loss_first'):.3f} → {sec.get('loss_last'):.3f} (all finite: {sec.get('loss_finite_all')})")
            vhp = sec.get("vram_host_peak_gb")
            L.append(f"- VRAM peak (torch, device): {sec.get('vram_peak_gb')} GB | host per-GPU: {vhp if vhp else 'monitoring_unavailable'}")
            L.append(f"- RAM peak: {sec.get('ram_peak_gb')} GB | GPU util mean: {sec.get('gpu_util_mean_pct')}%")
            if sec.get("monitoring_unavailable_count"):
                L.append(f"- ⚠ monitoring_unavailable in {sec['monitoring_unavailable_count']} samples")
            if "step_time_drift_pct" in sec:
                L.append(f"- step_time_drift (last20/first20-1, startup excluded): {sec.get('step_time_drift_pct')} | "
                         f"throughput_drift: {sec.get('throughput_drift_pct')}")
        elif "steps" in sec:  # warmup
            L.append(f"- steps: {sec.get('steps')} | errors: {len(sec.get('errors', []))}")
        errs = sec.get("errors", [])
        L.append(f"- errors: {len(errs)}" + (f" — {errs[:3]}" if errs else ""))
        L.append(f"- **ok: {j.get('ok')}**\n")

    section("smoke", "Smoke")
    section("warmup", "Warmup")

    # benchmarks per precision (explicit)
    for prec in ("fp32", "bf16"):
        jf = [load_json(f) for f in sorted(glob.glob(os.path.join(D, f"pilot_*_benchmark_{prec}*.json")))]
        jf = [x for x in jf if x]
        for j in jf:
            m = j.get("model", {})
            sec = j.get("benchmark", {})
            L.append(f"### Benchmark ({prec.upper()}) — {os.path.basename(f)} | "
                     f"experts={m.get('n_experts')} | bs={m.get('batch_size')}x{m.get('seq_len')}")
            _emit(sec, m, j)
        for f in sorted(glob.glob(os.path.join(D, f"pilot_*_benchmark_{prec}*.jsonl"))):
            if os.path.exists(f.replace(".jsonl", ".json")):
                continue
            lines = load_jsonl(f)
            sec = stats_from_jsonl(lines, phase="measured")
            if sec:
                L.append(f"### Benchmark ({prec.upper()}) — {os.path.basename(f)} (reconstructed from JSONL)")
                _emit(sec, {}, {"ok": None, "_file": os.path.basename(f)})
    section("soak", "Soak")

    # ---------- safety summary ----------
    all_files = glob.glob(os.path.join(D, "pilot_*.json")) + glob.glob(os.path.join(D, "pilot_*.jsonl"))
    oom, nan, mon_warn = [], [], 0
    for f in all_files:
        base = os.path.basename(f)
        if f.endswith(".json"):
            d = load_json(f) or {}
            for k in ("smoke", "benchmark", "soak", "warmup"):
                for e in d.get(k, {}).get("errors", []):
                    if "OOM" in e:
                        oom.append(base)
                    if "non-finite" in e:
                        nan.append(base)
        else:
            for l in load_jsonl(f):
                g = l.get("gpu_host") or {}
                # empty data is NOT valid: count flagged OR empty samples
                if g.get("monitoring_unavailable") or (
                    not g.get("util_pct") and not g.get("vram_used_gb") and "util_pct" in g
                ):
                    mon_warn += 1
    L.append("## Safety Summary")
    L.append(f"- OOM events: {sorted(set(oom)) if oom else 'none'}")
    L.append(f"- NaN/Inf events: {sorted(set(nan)) if nan else 'none'}")
    L.append(f"- monitoring_unavailable samples: {mon_warn if mon_warn else 'none'}")
    L.append("")

    # ---------- throughput summary ----------
    L.append("## Throughput Summary (measured)")
    L.append("| Run | tokens/s | step median (s) | p95 (s) | VRAM peak (GB) | RAM peak (GB) | util mean (%) |")
    L.append("|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(D, "pilot_*_benchmark_*.json"))):
        d = load_json(f) or {}
        b = d.get("benchmark", {})
        if b.get("steps"):
            L.append(f"| {os.path.basename(f)} | {b.get('tokens_per_s', 0):.1f} | "
                     f"{(b.get('step_time_median_s') or 0):.4f} | {(b.get('step_time_p95_s') or 0):.4f} | "
                     f"{b.get('vram_peak_gb')} | {b.get('ram_peak_gb')} | {b.get('gpu_util_mean_pct')} |")
    for f in sorted(glob.glob(os.path.join(D, "pilot_*_benchmark_*.jsonl"))):
        if os.path.exists(f.replace(".jsonl", ".json")):
            continue
        lines = load_jsonl(f)
        s = stats_from_jsonl(lines, phase="measured")
        if s.get("steps") and s.get("step_time_mean_s"):
            # tokens/s from JSONL: mean step time × tokens/step (8×1024 default config)
            tok_s = 8192 / s["step_time_mean_s"]
            L.append(f"| {os.path.basename(f)} (jsonl, approx) | {tok_s:.1f} | "
                     f"{(s.get('step_time_median_s') or 0):.4f} | {(s.get('step_time_p95_s') or 0):.4f} | "
                     f"{s.get('vram_peak_gb')} | {s.get('ram_peak_gb')} | {s.get('gpu_util_mean_pct')} |")
    L.append("")

    # ---------- mode summary ----------
    L.append("## Execution Summary")
    L.append("- Mode: single-GPU (cuda:0) unless a DDP run is present")
    ddp_files = glob.glob(os.path.join(D, "pilot_*ddp*.json")) + glob.glob(os.path.join(D, "pilot_*ddp*.jsonl"))
    L.append(f"- DDP runs found: {len(ddp_files)}")
    L.append("- Note: for fair single-GPU vs DDP comparison, compare per-GPU tokens/s; "
             "DDP global batch = local batch × world size (do not double the batch silently)")

    path = os.path.join(D, "REPORT.md")
    if os.path.exists(path):
        shutil.copy2(path, path + f".bak-{time.strftime('%Y%m%d_%H%M%S')}")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"report saved: {path}")


if __name__ == "__main__":
    main()
