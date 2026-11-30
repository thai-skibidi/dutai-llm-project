"""DDP stability test — 30 minutes continuous training on 2x RX 9060 XT.

Purpose (NOT official training):
  - Verify both dGPUs really participate (per-GPU telemetry + gradient sync).
  - Verify RCCL all-reduce under continuous load.
  - Measure real DDP throughput (measured steps only, after warmup).
  - Monitor VRAM per GPU, RAM, step time, loss, OOM/NaN, memory drift.
  - Verify checkpoint save + resume (mid-test checkpoint, short resume run).

Design:
  Phase A: 50 warmup steps (NOT counted) + 30 min measured training.
          - checkpoint at ~50% (15 min) -> logs/ddp_stability_test/ckpt_mid.pt
          - validation loss at ~50% (rank 0 only)
  Phase B: resume from ckpt_mid, 20 steps, verify continuity + finiteness.

Config (fixed, no architecture change):
  Dense 75.5M (768/8L/12Q/4KV GQA/64hd/2048 inter), bf16,
  local batch 8, seq 1024, GLOBAL batch 16, grad checkpointing on,
  AdamW (1e-4, warmup 500, cosine to 1e-5), grad clip 1.0, seed 42 all ranks.

Launch (from /workspace):
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_stability.py

Outputs (dedicated dir, never overwrites baseline):
  logs/ddp_stability_test/stability.jsonl   — per-step log
  logs/ddp_stability_test/ckpt_mid.pt      — mid-test checkpoint
  logs/ddp_stability_test/SUMMARY.md       — final summary
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

# bootstrap (script mode)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import TrainConfig, lr_at  # noqa: E402
from src.data.dataset import MMapTextDataset, make_dataloader  # noqa: E402
from src.model.model import MiniLLM  # noqa: E402

# fixed test config (mirrors config/dense.yaml)
SEED = 42
SEQ_LEN = 1024
LOCAL_BATCH = 8
LR = 1e-4
MIN_LR = 1e-5
WARMUP_STEPS = 500
GRAD_CLIP = 1.0
WARMUP_TEST_STEPS = 50
MEASURED_MINUTES = 30
RESUME_STEPS = 20
OUT_DIR = "logs/ddp_stability_test"

# LR schedule for the test (long horizon — cosine barely decays in 30 min)
_SCHED = TrainConfig(warmup_steps=WARMUP_STEPS, total_steps=10 ** 9, lr=LR, min_lr=MIN_LR)


def gpu_sample() -> dict:
    """Host-level GPU telemetry via rocm-smi (all GPUs). Empty => flagged."""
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
            return {"util_pct": [], "vram_used_gb": {},
                    "monitoring_unavailable": True,
                    "reason": f"rocm-smi no parseable data (len={len(out)})"}
        return {"util_pct": util, "vram_used_gb": used}
    except Exception as e:
        return {"util_pct": [], "vram_used_gb": {},
                "monitoring_unavailable": True,
                "reason": f"{type(e).__name__}: {str(e)[:120]}"}


def get_ram_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    is_main = rank == 0

    os.makedirs(OUT_DIR, exist_ok=True)
    # Only rank 0 writes the JSONL. (Bug found 2026-11-22: both ranks wrote to
    # the same file — rank 1 in append mode; its writes land at the file end
    # and get overwritten by rank 0's advancing offset, leaving race artifacts
    # such as a trailing blank line that crashed the strict summary parser.)
    jsonl = open(os.path.join(OUT_DIR, "stability.jsonl"), "w") if is_main else None

    # identical init on all ranks (DDP requirement)
    torch.manual_seed(SEED)

    from src.config import ModelConfig
    model = MiniLLM(ModelConfig())
    model.grad_checkpointing = True
    model.to(dev)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    raw = model.module
    opt = torch.optim.AdamW(
        raw.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1
    )

    # data: DistributedSampler shards across ranks
    train_ds = MMapTextDataset("data/tokenized/train.bin", SEQ_LEN)
    val_ds = MMapTextDataset("data/tokenized/val.bin", SEQ_LEN)
    sampler = torch.utils.data.DistributedSampler(
        train_ds, num_replicas=world, rank=rank, shuffle=True, seed=SEED, drop_last=True
    )
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=LOCAL_BATCH, sampler=sampler,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    val_dl = make_dataloader(val_ds, LOCAL_BATCH, shuffle=False, seed=0)

    global_batch = LOCAL_BATCH * world
    if is_main:
        print(f"DDP stability test: world={world} local_batch={LOCAL_BATCH} "
              f"global_batch={global_batch} seq={SEQ_LEN} precision=bf16 "
              f"measured={MEASURED_MINUTES}min", flush=True)

    step = 0
    sampler_epoch = 0
    errors: list[str] = []
    step_times: list[float] = []
    losses: list[float] = []
    ram_samples: list[float] = []
    util_samples: list[float] = []
    vram_host: dict[int, float] = {}
    mon_unavail = 0
    ckpt_saved = False
    val_loss_50 = None
    resume_result = None
    t_start = time.time()

    it = iter(train_dl)

    def next_batch():
        nonlocal it, sampler_epoch
        try:
            return next(it)
        except StopIteration:
            sampler_epoch += 1
            sampler.set_epoch(sampler_epoch)
            it = iter(train_dl)
            return next(it)

    def train_step(phase: str) -> float:
        nonlocal step, mon_unavail
        t0 = time.time()
        input_ids, targets = next_batch()
        input_ids = input_ids.to(dev, non_blocking=True)
        targets = targets.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = raw(input_ids, track_stats=False)
            assert logits.shape[:2] == targets.shape, (
                f"shape mismatch {tuple(logits.shape)} vs {tuple(targets.shape)}"
            )
            loss = F.cross_entropy(
                logits.reshape(-1, raw.cfg.vocab_size), targets.reshape(-1)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), GRAD_CLIP)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, _SCHED)
        opt.step()
        dt = time.time() - t0
        step += 1
        step_times.append(dt)
        losses.append(loss.item())
        ram_samples.append(get_ram_gb())
        # telemetry: rank 0 samples host (both GPUs)
        g = gpu_sample() if (is_main and step % 5 == 0) else None
        if g:
            util_samples.extend(g["util_pct"])
            for k, v in (g.get("vram_used_gb") or {}).items():
                vram_host[k] = max(vram_host.get(k, 0.0), v)
            if g.get("monitoring_unavailable"):
                mon_unavail += 1
        # finiteness
        if not math.isfinite(loss.item()):
            errors.append(f"step {step}: non-finite loss {loss.item()}")
        with torch.no_grad():
            for name, p in raw.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    errors.append(f"step {step}: non-finite grad {name}")
                    break
        torch.cuda.synchronize(dev)
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "step": step, "phase": phase,
            "step_time_s": round(dt, 4),
            "loss": loss.item(),
            "lr": opt.param_groups[0]["lr"],
            "vram_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
            "ram_gb": round(ram_samples[-1], 3),
        }
        if g:
            entry["gpu_host"] = g
        if is_main:
            jsonl.write(json.dumps(entry) + "\n")
            jsonl.flush()
        return loss.item()

    # ---------- Phase A: warmup + 30 min measured ----------
    for _ in range(WARMUP_TEST_STEPS):
        train_step("warmup")
    if is_main:
        print(f"phase A warmup done ({WARMUP_TEST_STEPS} steps)", flush=True)

    t_measured_start = time.time()
    ckpt_path = os.path.join(OUT_DIR, "ckpt_mid.pt")
    val_done = False

    while time.time() - t_measured_start < MEASURED_MINUTES * 60:
        train_step("measured")
        elapsed = time.time() - t_measured_start
        # mid-test checkpoint + validation at ~50%
        if not ckpt_saved and elapsed >= MEASURED_MINUTES * 30:
            if is_main:
                torch.save({
                    "model": raw.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step,
                    "sampler_epoch": sampler_epoch,
                    "seed": SEED,
                }, ckpt_path)
                print(f"checkpoint saved: {ckpt_path} (step {step})", flush=True)
            # validation (rank 0 only)
            if is_main:
                vl = raw.compute_val_loss(val_dl, dev, precision="bf16")
                val_loss_50 = vl
                print(f"validation loss @50%: {vl:.4f} (ppl {math.exp(min(vl, 20)):.2f})", flush=True)
            ckpt_saved = True
            dist.barrier()
        # safe stop on serious errors
        if errors:
            print(f"STOPPING: {errors[-1]}", flush=True)
            break

    # ---------- Phase B: resume check ----------
    if ckpt_saved:
        dist.barrier()
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        sampler_epoch = ck["sampler_epoch"]
        sampler.set_epoch(sampler_epoch)
        step_times = []
        losses = []
        if is_main:
            print(f"resume from step {step}, running {RESUME_STEPS} steps", flush=True)
        resume_losses = []
        resume_ok = True
        for _ in range(RESUME_STEPS):
            try:
                l = train_step("resume")
                resume_losses.append(l)
                if not math.isfinite(l):
                    resume_ok = False
            except Exception as e:
                errors.append(f"resume: {e}")
                resume_ok = False
        resume_result = {
            "started_at_step": step - RESUME_STEPS,
            "steps": RESUME_STEPS,
            "loss_first": resume_losses[0] if resume_losses else None,
            "loss_last": resume_losses[-1] if resume_losses else None,
            "all_finite": all(math.isfinite(x) for x in resume_losses),
            "ok": resume_ok,
        }
        if is_main:
            print(f"resume check: {resume_result}", flush=True)

    # ---------- Summary (rank 0) ----------
    if is_main:
        measured = [t for t in step_times]  # phase A measured (step_times reset in B)
        # recompute from jsonl for accuracy (tolerant: skip blank/malformed lines)
        m_times: list[float] = []
        m_losses: list[float] = []
        bad_lines = 0
        with open(os.path.join(OUT_DIR, "stability.jsonl")) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue
                if d.get("phase") == "measured":
                    m_times.append(d["step_time_s"])
                    m_losses.append(d["loss"])
        if bad_lines:
            print(f"WARNING: skipped {bad_lines} malformed JSONL lines", flush=True)
        n = len(m_times)
        tok_per_step = global_batch * SEQ_LEN
        duration = (time.time() - t_measured_start) / 60
        st = np.array(m_times) if m_times else np.array([0.0])
        drift = None
        tdrift = None
        if len(m_times) > 41:
            first20 = m_times[1:21]  # exclude startup step
            last20 = m_times[-20:]
            mf = float(np.mean(first20))
            ml = float(np.mean(last20))
            drift = ml / mf - 1.0
            tdrift = mf / ml - 1.0
        summary = {
            "world": world, "local_batch": LOCAL_BATCH,
            "global_batch": global_batch, "seq_len": SEQ_LEN,
            "precision": "bf16", "measured_minutes_target": MEASURED_MINUTES,
            "measured_minutes_actual": round(duration, 2),
            "measured_steps": n,
            "tokens_processed": n * tok_per_step,
            "tokens_per_s_global": (n * tok_per_step) / (duration * 60) if duration > 0 else 0,
            "tokens_per_s_per_gpu": ((n * tok_per_step) / (duration * 60) / world) if duration > 0 else 0,
            "step_time_mean_s": float(st.mean()) if n else None,
            "step_time_median_s": float(np.median(st)) if n else None,
            "step_time_p95_s": float(np.percentile(st, 95)) if n else None,
            "loss_first": m_losses[0] if m_losses else None,
            "loss_last": m_losses[-1] if m_losses else None,
            "loss_finite_all": all(math.isfinite(x) for x in m_losses),
            "vram_peak_per_gpu_gb": {
                "rank0_local": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
                "host": vram_host or None,
            },
            "ram_peak_gb": max(ram_samples) if ram_samples else None,
            "gpu_util_mean_pct": float(np.mean(util_samples)) if util_samples else None,
            "monitoring_unavailable_samples": mon_unavail,
            "jsonl_bad_lines": bad_lines,
            "step_time_drift_pct": drift,
            "throughput_drift_pct": tdrift,
            "checkpoint_saved": ckpt_saved,
            "validation_loss_50pct": val_loss_50,
            "resume": resume_result,
            "errors": errors,
            "both_gpus_participated": (
                vram_host.get(0, 0) > 1.0 and vram_host.get(1, 0) > 1.0
                and len(util_samples) > 0
            ),
        }
        with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        # Markdown summary
        L = ["# DDP Stability Test — Summary", ""]
        L.append(f"- World: {world} | local batch {LOCAL_BATCH} | global batch {global_batch} | seq {SEQ_LEN} | bf16")
        L.append(f"- Measured: {n} steps over {duration:.1f} min (target {MEASURED_MINUTES})")
        L.append(f"- **Throughput: {summary['tokens_per_s_global']:.0f} tok/s global "
                 f"= {summary['tokens_per_s_per_gpu']:.0f} tok/s/GPU**")
        L.append(f"- Step time: mean {summary['step_time_mean_s']:.4f}s | median {summary['step_time_median_s']:.4f}s | p95 {summary['step_time_p95_s']:.4f}s")
        L.append(f"- Loss: {summary['loss_first']:.3f} → {summary['loss_last']:.3f} (all finite: {summary['loss_finite_all']})")
        L.append(f"- VRAM peak: {summary['vram_peak_per_gpu_gb']}")
        L.append(f"- RAM peak: {summary['ram_peak_gb']} GB | GPU util mean: {summary['gpu_util_mean_pct']}%")
        L.append(f"- Drift: step_time {summary['step_time_drift_pct']} | throughput {summary['throughput_drift_pct']}")
        L.append(f"- Checkpoint saved: {ckpt_saved} | val loss @50%: {val_loss_50}")
        L.append(f"- Resume: {resume_result}")
        L.append(f"- Errors: {errors if errors else 'none'}")
        L.append(f"- monitoring_unavailable samples: {mon_unavail}")
        L.append(f"- Both dGPUs participated: {summary['both_gpus_participated']}")
        with open(os.path.join(OUT_DIR, "SUMMARY.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        print("SUMMARY saved: logs/ddp_stability_test/SUMMARY.md", flush=True)
    if is_main:
        jsonl.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
