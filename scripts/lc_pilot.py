"""Long-context fine-tune PILOT runner (100 steps) — measures what the full
15,000-step run will need.

Steps:
  1. Check free GPU VRAM (abort if insufficient — do NOT run into an OOM).
  2. Run the pilot (config/dense_129m_lc4096_pilot.yaml: 100 finetune steps,
     resume from dense_129m_best, RoPE base-scaling 2x, seq_len 4096, batch 1).
  3. Parse the JSONL log -> peak VRAM, avg s/step, host RAM, swap.
  4. Estimate the total wall-clock time for the full 15,000-step run.

Writes: logs/lc_pilot_summary.json + prints a summary.
Does NOT touch the official dense_129m_lc4096_* checkpoints (pilot prefix).
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config  # noqa: E402
from src.train import run_training  # noqa: E402

CONFIG = "config/dense_129m_lc4096_pilot.yaml"
MIN_FREE_VRAM_GB = 12.0  # the 4096/batch1/bf16 run needs ~10-14 GB headroom


def free_vram_gb() -> float | None:
    """Free VRAM on cuda:0 (GB), or None if no GPU."""
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(0)
    return free / 1e9


def preflight_collision_check(tcfg, prefix: str, check_wrapper_files: bool) -> None:
    """ABORT (exit 4) if a pilot output path already exists. We do NOT delete,
    rename, or overwrite any existing file — the run is simply not started. On
    collision we ONLY print to stdout and exit 4 (no file writes).

    Division of responsibility:
      - check_wrapper_files=True (used by --preflight, called by the wrapper
        BEFORE it opens the run log): check ALL 6 output paths, including the
        wrapper's own log (lc_pilot_run.log) and result marker
        (lc_pilot_result.txt). This catches a previous run before the wrapper
        opens the log.
      - check_wrapper_files=False (used by the normal-mode safety net, called
        AFTER the wrapper has already opened lc_pilot_run.log): check only the
        4 PILOT-owned paths (summary, training log, checkpoints, checkpoint
        tmp). It does NOT check the wrapper's log/result — those were just
        created by the wrapper and are the wrapper's responsibility.

    Pilot-owned paths (always checked):
      - logs/lc_pilot_summary.json
      - logs/{prefix}.jsonl          (training log — train.py appends)
      - checkpoints/{prefix}_*.pt
      - checkpoints/{prefix}_*.pt.tmp
    Wrapper-owned paths (checked only when check_wrapper_files=True):
      - logs/lc_pilot_run.log
      - logs/lc_pilot_result.txt
    """
    import glob
    log_dir = tcfg.log_dir
    ckpt_dir = tcfg.ckpt_dir
    candidates = [
        os.path.join(log_dir, "lc_pilot_summary.json"),
        os.path.join(log_dir, f"{prefix}.jsonl"),
    ]
    candidates.extend(sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_*.pt"))))
    candidates.extend(sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_*.pt.tmp"))))
    if check_wrapper_files:
        candidates = [
            os.path.join(log_dir, "lc_pilot_run.log"),
            os.path.join(log_dir, "lc_pilot_result.txt"),
        ] + candidates
    existing = [p for p in candidates if os.path.exists(p)]
    if existing:
        print("ERROR: preflight collision — pilot output path(s) already exist:",
              flush=True)
        for p in existing:
            print(f"  {p}", flush=True)
        print("ABORT: refusing to start (would mix/overwrite a previous run). "
              "Remove the listed files manually to re-run; this script does NOT "
              "auto-delete. (No files were written or modified.)", flush=True)
        sys.exit(4)
    print("preflight collision check: PASS (no existing pilot output paths)",
          flush=True)


def run_preflight_only() -> None:
    """--preflight mode (called by the wrapper BEFORE it opens the run log):
    check ALL 6 output paths and exit 0 (clean) or 4 (collision). On collision,
    ONLY print to stdout (no file writes)."""
    _mcfg, tcfg = load_config(CONFIG)
    tcfg._config_name = os.path.basename(CONFIG)
    prefix = os.path.basename(tcfg._config_name).replace(".yaml", "")
    assert prefix == "dense_129m_lc4096_pilot", \
        f"unexpected pilot prefix: {prefix}"
    preflight_collision_check(tcfg, prefix, check_wrapper_files=True)
    sys.exit(0)


def main() -> None:
    # 1. GPU VRAM gate
    free = free_vram_gb()
    if free is None:
        print("ERROR: no GPU available. Aborting pilot.", flush=True)
        sys.exit(1)
    print(f"free VRAM (cuda:0): {free:.2f} GB (need >= {MIN_FREE_VRAM_GB} GB)",
          flush=True)
    if free < MIN_FREE_VRAM_GB:
        print(f"ERROR: insufficient free VRAM ({free:.2f} GB < "
              f"{MIN_FREE_VRAM_GB} GB). Aborting — do not run into an OOM.",
              flush=True)
        sys.exit(1)

    # 2. load config + set prefix
    mcfg, tcfg = load_config(CONFIG)
    # CRITICAL: train.py derives the log/checkpoint prefix from
    # tcfg._config_name (default "run" if unset). Set it explicitly so the
    # pilot writes to the PILOT prefix, not "run_*" or an official prefix.
    tcfg._config_name = os.path.basename(CONFIG)  # "dense_129m_lc4096_pilot.yaml"
    prefix = os.path.basename(tcfg._config_name).replace(".yaml", "")
    # SAFETY: the pilot prefix must be the pilot prefix and must NOT EXACTLY
    # equal any official prefix (which would overwrite the same checkpoint
    # files). Being a superset (e.g. "dense_129m_lc4096_pilot" vs official
    # "dense_129m_lc4096") is SAFE — the files are distinct and the retention
    # glob ("{prefix}_step*.pt") does not match the official files.
    assert prefix == "dense_129m_lc4096_pilot", \
        f"unexpected pilot prefix: {prefix}"
    for official in ("dense_129m", "dense_129m_lc4096", "moe4"):
        assert prefix != official, \
            f"pilot prefix {prefix} EXACTLY equals official {official} (would overwrite)"
    print(f"pilot prefix: {prefix} (log: {tcfg.log_dir}/{prefix}.jsonl, "
          f"ckpt: {tcfg.ckpt_dir}/{prefix}_*.pt)", flush=True)

    # 2b. PREFLIGHT safety net: abort if any PILOT-owned output path already
    # exists (protects against a second run mixing/overwriting a previous
    # run's training log/checkpoint). check_wrapper_files=False: the wrapper's
    # own log (lc_pilot_run.log) and result marker were just created by the
    # wrapper and are the wrapper's responsibility, so they are NOT checked here.
    preflight_collision_check(tcfg, prefix, check_wrapper_files=False)

    # 3. run the pilot
    t0 = time.time()
    res = run_training(mcfg, tcfg, torch.device("cuda:0"))
    wall = time.time() - t0
    print(f"\n=== PILOT DONE: reason={res['stop_reason']} "
          f"steps={res['step']} wall={wall:.1f}s ===", flush=True)

    # 4. parse the log (use the ACTUAL prefix, not a hardcoded name). Because the
    # preflight check guarantees the log did NOT exist before this run, the log
    # contains exactly ONE run's records (train.py appends, but the file is new).
    log_path = os.path.join(tcfg.log_dir, f"{prefix}.jsonl")
    peak_vram = 0.0
    step_times = []
    ram_vals = []
    with open(log_path) as f:
        for line in f:
            e = json.loads(line)
            if "loss" not in e:
                continue
            peak_vram = max(peak_vram, e.get("vram_gb", 0.0))
            step_times.append(e.get("step_time_s", 0.0))
            ram_vals.append(e.get("ram_gb", 0.0))

    # NOTE on avg_s_per_step: each logged step_time_s is the AVERAGE of the
    # log_interval (10) steps in that group (train.py: step_time / log_interval).
    # So avg_s_per_step = mean of per-group averages — a valid per-step estimate
    # (groups are similar), NOT the sum of individual step times. The first
    # group is skipped (it includes compile/warmup overhead).
    steady = step_times[1:] if len(step_times) > 1 else step_times
    avg_s_step = sum(steady) / max(1, len(steady))
    avg_ram = sum(ram_vals) / max(1, len(ram_vals))

    # host swap (read /proc/meminfo)
    swap_used_gb = None
    try:
        with open("/proc/meminfo") as f:
            info = {}
            for line in f:
                k, _, v = line.partition(":")
                info[k.strip()] = int(v.strip().split()[0])  # kB
        swap_used_gb = (info.get("SwapTotal", 0) -
                        info.get("SwapFree", 0)) / 1e6
    except Exception:
        pass

    # 4. estimate the full 15,000-step run
    full_steps = 15000
    est_seconds = avg_s_step * full_steps
    est_hours = est_seconds / 3600

    summary = {
        # ACTUAL number of training steps (NOT the number of log records, which
        # is steps / log_interval). res["step"] is the final global step; the
        # pilot ran (res["step"] - step_offset) fine-tune steps.
        "pilot_steps": res["step"] - tcfg.step_offset,
        "n_log_records": len(step_times),
        "peak_vram_gb": round(peak_vram, 2),
        "avg_s_per_step": round(avg_s_step, 3),
        "avg_s_per_step_note": "mean of per-group (log_interval=10) averages; first group (warmup) excluded",
        "avg_host_ram_gb": round(avg_ram, 2),
        "swap_used_gb": round(swap_used_gb, 2) if swap_used_gb is not None else None,
        "pilot_wall_s": round(wall, 1),
        "final_step": res["step"],
        "stop_reason": res["stop_reason"],
        "est_full_15000_steps_hours": round(est_hours, 1),
        "est_full_15000_steps_days": round(est_hours / 24, 2),
    }
    out_path = os.path.join(tcfg.log_dir, "lc_pilot_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PILOT SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    if "--preflight" in sys.argv:
        # --preflight mode: check the output paths and exit 0 (clean) or 4
        # (collision). On collision, ONLY print to stdout (no file writes).
        # Called by the wrapper BEFORE it opens the run log.
        run_preflight_only()
    else:
        main()
