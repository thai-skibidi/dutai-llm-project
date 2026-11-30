"""DDP benchmark — 50 warmup + 300 measured steps on 2x RX 9060 XT.

For fair comparison with the single-GPU pilot benchmark:
  SAME model (Dense 75.5M), SAME precision (bf16), SAME seq_len (1024),
  SAME local batch (8), SAME data. Global batch = 16 (2x local).

Compare:
  single-GPU: tokens/s per GPU (pilot_dense_benchmark_bf16)
  DDP:        tokens/s per GPU AND global (this script)
  speedup     = DDP global / single-GPU

Launch (from /workspace):
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_bench.py

Output: results/benchmark/ddp_bench_bf16.json (+ JSONL)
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

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import ModelConfig, TrainConfig, lr_at  # noqa: E402
from src.data.dataset import MMapTextDataset  # noqa: E402
from src.model.model import MiniLLM  # noqa: E402

SEED = 42
SEQ_LEN = 1024
LOCAL_BATCH = 8
WARMUP_STEPS = 50
MEASURED_STEPS = 300
# output dir overridable (e.g. DDP_BENCH_OUT_DIR=results/benchmark/ddp_final_audit_2026-11-22)
OUT_DIR = os.environ.get("DDP_BENCH_OUT_DIR", "results/benchmark")


def gpu_sample() -> dict:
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
    # Only rank 0 writes the JSONL. (Bug found 2026-11-22 in ddp_stability.py,
    # same pattern here: both ranks writing to one file corrupts it — rank 1
    # in append mode gets overwritten by rank 0's advancing offset, leaving a
    # trailing blank line that crashes the strict parser.)
    jsonl = open(os.path.join(OUT_DIR, "ddp_bench_bf16.jsonl"), "w") if is_main else None

    torch.manual_seed(SEED)
    model = MiniLLM(ModelConfig())
    model.grad_checkpointing = True
    model.to(dev)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    raw = model.module
    opt = torch.optim.AdamW(raw.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
    sched = TrainConfig(warmup_steps=500, total_steps=10 ** 9, lr=1e-4, min_lr=1e-5)

    train_ds = MMapTextDataset("data/tokenized/train.bin", SEQ_LEN)
    sampler = torch.utils.data.DistributedSampler(
        train_ds, num_replicas=world, rank=rank, shuffle=True, seed=SEED, drop_last=True
    )
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=LOCAL_BATCH, sampler=sampler,
        num_workers=2, pin_memory=True, drop_last=True,
    )

    global_batch = LOCAL_BATCH * world
    if is_main:
        print(f"DDP bench: world={world} global_batch={global_batch} "
              f"seq={SEQ_LEN} bf16 warmup={WARMUP_STEPS} measured={MEASURED_STEPS}", flush=True)

    step = 0
    errors: list[str] = []
    it = iter(train_dl)

    def next_batch():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(train_dl)
            return next(it)

    def train_step(phase: str) -> float:
        nonlocal step
        t0 = time.perf_counter()  # high-resolution wall-clock (monotonic)
        input_ids, targets = next_batch()
        input_ids = input_ids.to(dev, non_blocking=True)
        targets = targets.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = raw(input_ids, track_stats=False)
            assert logits.shape[:2] == targets.shape
            loss = F.cross_entropy(
                logits.reshape(-1, raw.cfg.vocab_size), targets.reshape(-1)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, sched)
        opt.step()
        # sync BEFORE dt: dt must include the full GPU step (backward/optimizer
        # async tail). Bug found 2026-11-22: dt was computed before
        # loss.item()/sync, so step_time_s was CPU kernel-launch time only.
        torch.cuda.synchronize(dev)
        loss_val = loss.item()
        dt = time.perf_counter() - t0
        step += 1
        if not math.isfinite(loss_val):
            errors.append(f"step {step}: non-finite loss")
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "step": step, "phase": phase,
            "step_time_s": round(dt, 4),
            "loss": loss.item(),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
            "ram_gb": round(get_ram_gb(), 3),
        }
        if is_main and step % 5 == 0:
            entry["gpu_host"] = gpu_sample()
        if is_main:
            jsonl.write(json.dumps(entry) + "\n")
            jsonl.flush()
        return loss.item()

    for _ in range(WARMUP_STEPS):
        train_step("warmup")
    # drain the last warmup step's async GPU tail + align both ranks before
    # the measured region (so step 1 of the benchmark is not skewed)
    torch.cuda.synchronize(dev)
    dist.barrier()
    t_bench = time.perf_counter()
    for _ in range(MEASURED_STEPS):
        try:
            train_step("measured")
        except torch.cuda.OutOfMemoryError as e:
            errors.append(f"step {step}: OOM: {str(e)[:200]}")
            break
        except Exception as e:
            errors.append(f"step {step}: {e}")
            break
    dt_total = time.perf_counter() - t_bench

    # aggregate from jsonl (measured only)
    m_times: list[float] = []
    m_losses: list[float] = []
    vram_host: dict[int, float] = {}
    util: list[float] = []
    mon_unavail = 0
    if is_main:
        bad_lines = 0
        with open(os.path.join(OUT_DIR, "ddp_bench_bf16.jsonl")) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue
                if d.get("phase") != "measured":
                    continue
                m_times.append(d["step_time_s"])
                m_losses.append(d["loss"])
                g = d.get("gpu_host") or {}
                util.extend(g.get("util_pct") or [])
                for k, v in (g.get("vram_used_gb") or {}).items():
                    vram_host[k] = max(vram_host.get(k, 0.0), v)
                if g.get("monitoring_unavailable"):
                    mon_unavail += 1
        n = len(m_times)
        tok_per_step = global_batch * SEQ_LEN
        st = np.array(m_times) if m_times else np.array([0.0])
        report = {
            "mode": "ddp_benchmark",
            "precision": "bf16",
            "world": world,
            "local_batch": LOCAL_BATCH,
            "global_batch": global_batch,
            "seq_len": SEQ_LEN,
            "warmup_steps_internal": WARMUP_STEPS,
            "measured_steps": n,
            "tokens_processed": n * tok_per_step,
            "tokens_per_s_global": (n * tok_per_step) / dt_total if dt_total > 0 else 0,
            "tokens_per_s_per_gpu": ((n * tok_per_step) / dt_total / world) if dt_total > 0 else 0,
            "step_time_mean_s": float(st.mean()) if n else None,
            "step_time_median_s": float(np.median(st)) if n else None,
            "step_time_p95_s": float(np.percentile(st, 95)) if n else None,
            "loss_first": m_losses[0] if m_losses else None,
            "loss_last": m_losses[-1] if m_losses else None,
            "loss_finite_all": all(math.isfinite(x) for x in m_losses),
            "vram_peak_local_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
            "vram_host_peak_gb": vram_host or None,
            "gpu_util_mean_pct": float(np.mean(util)) if util else None,
            "monitoring_unavailable_samples": mon_unavail,
            "jsonl_bad_lines": bad_lines,
            "errors": errors,
            "ok": not errors,
        }
        with open(os.path.join(OUT_DIR, "ddp_bench_bf16.json"), "w") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2), flush=True)
    if is_main:
        jsonl.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
