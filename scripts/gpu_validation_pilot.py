"""GPU validation pilot — end-to-end hardware verification for the DUTAI mini-LLM.

Reuses the project's REAL training path (src.train.run_training, src.config,
src.model, src.data) rather than re-implementing a pipeline. CPU/Gloo logic was
already verified; this runner exercises the real ROCm/RCCL hardware.

Modes:
  selftest  : exercise the logging pipeline (no GPU) — verifies run.log,
             events.jsonl, metrics.csv, tracebacks.log, summary.json.
  identity  : GPU identity + allocation (Test 1). Run on each visible GPU.
  smoke     : single-GPU model smoke on real data (Test 2).
  ddp       : dual-GPU DDP test (Test 3). Launch via torchrun (2 procs).
  pilot     : short training pilot on the real training path (Test 4).
             Single-GPU or DDP (launch via torchrun).
  resume    : checkpoint reload + a few more steps (Test 5).
  validate  : validation on real val data (Test 6).
  probe     : bounded batch-size probe (Phase E).

Structured logging (per run, in --rundir, default test-results/gpu-pilot-<ts>):
  run.log, events.jsonl, metrics.csv, environment.json, config_snapshot.yaml,
  summary.json, tracebacks.log, checkpoint/

Safety: read-only preflight is separate. This runner does NOT stop/kill any
process, does NOT overwrite the official config or checkpoints (it writes to its
own --rundir), and does NOT run full training. DDP ranks exit on timeout/cleanup
so a dead rank does not hang the other forever.

Launch examples (inside container dutai-llm, from /workspace).
Default config is config/dense_129m.yaml (the intended target architecture);
pass --config to override (e.g. config/dense.yaml, config/moe4.yaml):
  # single-GPU smoke (default 129M config)
  python3 scripts/gpu_validation_pilot.py --mode smoke
  # dual-GPU DDP test
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
      scripts/gpu_validation_pilot.py --mode ddp
  # short pilot (single GPU)
  python3 scripts/gpu_validation_pilot.py --mode pilot --steps 120
  # short pilot (dual-GPU DDP)
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
      scripts/gpu_validation_pilot.py --mode pilot --steps 120
  # explicit override to another config
  python3 scripts/gpu_validation_pilot.py --mode smoke --config config/dense.yaml
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

# Bootstrap: works both as a script and as -m
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.config import ModelConfig, TrainConfig, load_config, save_config  # noqa: E402
from src.data.dataset import MMapTextDataset, make_dataloader  # noqa: E402
from src.model.model import MiniLLM  # noqa: E402
from src.train import run_training, set_seed  # noqa: E402

DTYPE_MAP = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class PilotLogger:
    def __init__(self, rundir: str, run_id: str):
        self.rundir = rundir
        self.run_id = run_id
        os.makedirs(rundir, exist_ok=True)
        os.makedirs(os.path.join(rundir, "checkpoint"), exist_ok=True)
        self.log_path = os.path.join(rundir, "run.log")
        self.events_path = os.path.join(rundir, "events.jsonl")
        self.metrics_path = os.path.join(rundir, "metrics.csv")
        self.tb_path = os.path.join(rundir, "tracebacks.log")
        self.summary_path = os.path.join(rundir, "summary.json")
        self._metrics_header_written = False
        self._t0 = time.time()
        self._results = {}
        self._warnings = []
        self._errors = []
        self._training_plan = None
        self._log("INFO", f"run start id={run_id} rundir={rundir}")

    def _ts(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S")

    def _log(self, level: str, msg: str, rank: int | None = None, gpu: str | None = None):
        line = f"{self._ts()} [{level}]"
        if rank is not None:
            line += f" rank={rank}"
        if gpu is not None:
            line += f" gpu={gpu}"
        line += f" {msg}"
        with open(self.log_path, "a") as f:
            f.write(line + "\n")
            f.flush()
        # print to stdout for live monitoring
        print(line, flush=True)

    def info(self, msg, rank=None, gpu=None): self._log("INFO", msg, rank, gpu)
    def warn(self, msg, rank=None, gpu=None):
        self._log("WARNING", msg, rank, gpu)
        self._warnings.append(msg)
    def error(self, msg, rank=None, gpu=None):
        self._log("ERROR", msg, rank, gpu)
        self._errors.append(msg)

    def event(self, etype: str, **fields):
        rec = {"ts": self._ts(), "event": etype, "run_id": self.run_id}
        rec.update(fields)
        with open(self.events_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def metric(self, **fields):
        if not self._metrics_header_written:
            keys = ["step", "epoch", "tokens_seen", "loss", "aux_loss", "lr",
                    "step_time_s", "tokens_per_s", "vram_gb", "ram_gb",
                    "grad_norm", "data_wait_s", "fwd_s", "bwd_s", "opt_s"]
            with open(self.metrics_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
            self._metrics_header_written = True
        with open(self.metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["step", "epoch", "tokens_seen", "loss",
                    "aux_loss", "lr", "step_time_s", "tokens_per_s", "vram_gb",
                    "ram_gb", "grad_norm", "data_wait_s", "fwd_s", "bwd_s", "opt_s"])
            w.writerow({k: fields.get(k, "") for k in w.fieldnames})

    def traceback(self, label: str):
        tb = traceback.format_exc()
        with open(self.tb_path, "a") as f:
            f.write(f"\n===== {self._ts()} {label} =====\n{tb}\n")
        self._log("ERROR", f"traceback captured: {label}")

    def result(self, name: str, ok: bool, detail: str = "", skipped: bool = False,
              skip_reason: str = ""):
        status = "SKIPPED" if skipped else ("PASS" if ok else "FAIL")
        self._results[name] = status
        self._log(status, f"{name}: {detail}" + (f" (skip: {skip_reason})" if skipped else ""),
                  )
        self.event("result", test=name, status=status, detail=detail,
                   skip_reason=skip_reason)

    def write_environment(self, env: dict):
        with open(os.path.join(self.rundir, "environment.json"), "w") as f:
            json.dump(env, f, indent=2)

    def set_training_plan(self, plan: dict):
        self._training_plan = plan
        if plan:
            self.event("training_plan", **plan)

    def write_config_snapshot(self, model_cfg, tcfg, base_config_path: str):
        save_config(model_cfg, tcfg, os.path.join(self.rundir, "config_snapshot.yaml"))
        # also record which base config was used (without overwriting it)
        with open(os.path.join(self.rundir, "config_snapshot.yaml"), "a") as f:
            f.write(f"\n# base_config: {base_config_path}\n")

    def finish(self, exit_code: int):
        status = "PASS" if all(v == "PASS" for v in self._results.values()) and self._results \
            else ("SKIPPED" if all(v == "SKIPPED" for v in self._results.values()) and self._results else "FAIL")
        summary = {
            "run_id": self.run_id,
            "status": status,
            "exit_code": exit_code,
            "runtime_s": round(time.time() - self._t0, 2),
            "start": self._ts(),
            "end": self._ts(),
            "tests": self._results,
            "training_plan": self._training_plan,
            "warnings": self._warnings,
            "errors": self._errors,
        }
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        self._log("INFO", f"run end status={status} exit_code={exit_code} "
                          f"runtime_s={summary['runtime_s']}")


# ---------------------------------------------------------------------------
# Environment snapshot
# ---------------------------------------------------------------------------
def _rocm_smi(*args) -> str:
    try:
        return subprocess.run(["rocm-smi", *args], capture_output=True, text=True,
                              timeout=30).stdout
    except Exception as e:
        return f"__UNAVAILABLE__ {type(e).__name__}: {str(e)[:120]}"


def _sha256(path: str) -> str:
    try:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        return f"unavailable: {type(e).__name__}"


def training_plan(model_cfg, tcfg, base_config_path: str) -> dict:
    """Architecture + batch arithmetic for the environment snapshot."""
    total_params, active_params = model_cfg.count_params()
    arch = "MoE" if model_cfg.is_moe else "Dense"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_bs = tcfg.batch_size
    grad_accum = tcfg.grad_accum_steps
    global_bs = local_bs * world * grad_accum
    return {
        "architecture_name": f"{arch}-{total_params / 1e6:.2f}M",
        "param_count_total": total_params,
        "param_count_active": active_params,
        "n_layers": model_cfg.n_layers,
        "d_model": model_cfg.d_model,
        "n_heads": model_cfg.n_heads,
        "n_kv_heads": model_cfg.n_kv_heads,
        "head_dim": model_cfg.head_dim,
        "intermediate_size": model_cfg.intermediate_size,
        "vocab_size": model_cfg.vocab_size,
        "max_context": model_cfg.max_context,
        "tie_weights": model_cfg.tie_weights,
        "n_experts": model_cfg.n_experts,
        "local_batch_size": local_bs,
        "world_size": world,
        "grad_accum_steps": grad_accum,
        "global_batch_size": global_bs,
        "sequence_length": tcfg.seq_len,
        "tokens_per_optimizer_step": global_bs * tcfg.seq_len,
        "precision": tcfg.precision,
        "grad_checkpointing": tcfg.grad_checkpointing,
        "config_path": base_config_path,
        "config_sha256": _sha256(base_config_path),
    }


def env_snapshot(rundir: str, base_config_path: str,
                model_cfg=None, tcfg=None) -> dict:
    gpus = []
    try:
        n = torch.cuda.device_count()
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "index": i,
                "name": props.name,
                "vram_total_gb": round(props.total_memory / 1e9, 3),
                "vram_used_gb": round(torch.cuda.memory_allocated(i) / 1e9, 3),
            })
    except Exception as e:
        gpus = [{"error": f"{type(e).__name__}: {str(e)[:120]}"}]
    # host-level VRAM via rocm-smi (read-only)
    smi_mem = _rocm_smi("--showmeminfo", "vram")
    smi_use = _rocm_smi("--showuse")
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "gpus_torch": gpus,
        "rocm_smi_vram": smi_mem if smi_mem.startswith("__") else _parse_smi_mem(smi_mem),
        "rocm_smi_use": smi_use if smi_use.startswith("__") else _parse_smi_use(smi_use),
        "rocm_smi_available": not smi_mem.startswith("__"),
        "os": _uname(),
        "kernel": os.uname().release,
        "container": "dutai-llm",
        "host_ram": _free_h(),
        "disk_free_workspace": _df_workspace(),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "roc_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "base_config": base_config_path,
        "training_plan": (training_plan(model_cfg, tcfg, base_config_path)
                          if model_cfg is not None and tcfg is not None else None),
        "process_args": sys.argv,
        "env_subset": {k: os.environ.get(k) for k in
                       ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                        "MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK")
                       if os.environ.get(k)},
    }


def _uname() -> str:
    try:
        return subprocess.run(["uname", "-a"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unavailable"


def _free_h() -> str:
    try:
        return subprocess.run(["free", "-h"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception:
        return ["unavailable"]


def _df_workspace() -> str:
    try:
        return subprocess.run(["df", "-h", "/workspace"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[-1]
    except Exception:
        return "unavailable"


def _parse_smi_mem(out: str) -> dict:
    res = {}
    cur = None
    for line in out.splitlines():
        if "GPU[" in line and "Total Memory" in line and "Used" not in line:
            cur = int(line.split("GPU[")[1].split("]")[0])
        elif cur is not None and "Used Memory" in line:
            res[f"gpu{cur}_used_gb"] = int(line.split(":")[-1].strip()) / 1e9
            cur = None
    return res


def _parse_smi_use(out: str) -> dict:
    res = {}
    for line in out.splitlines():
        if "GPU use" in line:
            idx = len(res)
            res[f"gpu{idx}_util_pct"] = int(line.split(":")[-1].strip().split("%")[0])
    return res


def dataset_fingerprints(tcfg) -> dict:
    out = {}
    for name in ("train_bin", "val_bin"):
        p = getattr(tcfg, name)
        try:
            out[name] = {
                "path": p,
                "size_bytes": os.path.getsize(p),
                "meta": json.load(open(p + ".meta.json")) if os.path.exists(p + ".meta.json") else None,
            }
        except Exception as e:
            out[name] = {"path": p, "error": f"{type(e).__name__}: {str(e)[:120]}"}
    return out


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------
def ddp_context() -> tuple[bool, int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=300))
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        return True, rank, world, torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(0)
    return False, 0, 1, torch.device("cuda:0")


# ---------------------------------------------------------------------------
# Test 1 — GPU identity and allocation
# ---------------------------------------------------------------------------
def test_identity(logger: PilotLogger, base_config_path: str) -> int:
    ddp, rank, world, device = ddp_context()
    logger.info(f"identity start rank={rank} world={world} device={device}", rank)
    code = 0
    try:
        n = torch.cuda.device_count()
        logger.info(f"visible cuda devices = {n}", rank)
        if ddp and world == 2:
            # both ranks must see exactly 2 devices (iGPU excluded)
            if n != 2:
                logger.error(f"expected 2 visible devices in DDP, got {n}", rank)
                code = 1
        for i in range(n):
            dev = torch.device(f"cuda:{i}")
            props = torch.cuda.get_device_properties(i)
            pci = _pci_bus_id(i)
            logger.info(f"gpu[{i}] name={props.name} vram_total_gb={props.total_memory/1e9:.2f} pci={pci}", rank)
            # small tensor + small forward/backward on this GPU
            x = torch.randn(64, 64, device=dev, requires_grad=True)
            y = (x @ x).sum()
            y.backward()
            finite = bool(torch.isfinite(y).item() and torch.isfinite(x.grad).all().item())
            logger.info(f"gpu[{i}] small fwd/bwd finite={finite}", rank)
            if not finite:
                code = 1
        logger.result("identity", code == 0, f"devices={n} rank={rank} world={world}")
    except Exception:
        logger.error("identity failed")
        logger.traceback("identity")
        logger.result("identity", False, "exception")
        code = 1
    finally:
        if ddp:
            try:
                dist.barrier()
                dist.destroy_process_group()
            except Exception as e:
                logger.warn(f"ddp shutdown: {e}", rank)
    return code


def _pci_bus_id(idx: int) -> str:
    try:
        out = subprocess.run(["rocm-smi", "--showpciinfo"], capture_output=True, text=True,
                            timeout=30).stdout
        for line in out.splitlines():
            if f"GPU[{idx}]" in line and ("Bus" in line or "Device" in line or "Vendor" in line):
                return line.strip()
        return "unavailable"
    except Exception:
        return "unavailable"


# ---------------------------------------------------------------------------
# Test 2 — single-GPU model smoke (real data)
# ---------------------------------------------------------------------------
def test_smoke(logger: PilotLogger, model_cfg, tcfg, base_config_path: str) -> int:
    device = torch.device("cuda:0")
    logger.info(f"smoke start device={device} precision={tcfg.precision} "
                f"batch={tcfg.batch_size} seq={tcfg.seq_len} grad_ckpt={tcfg.grad_checkpointing}")
    code = 0
    t_load0 = time.time()
    try:
        torch.manual_seed(42)
        model = MiniLLM(model_cfg).to(device)
        model.grad_checkpointing = tcfg.grad_checkpointing
        opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr,
                                betas=(tcfg.beta1, tcfg.beta2), weight_decay=tcfg.weight_decay)
        ds = MMapTextDataset(tcfg.train_bin, tcfg.seq_len)
        dl = make_dataloader(ds, tcfg.batch_size, shuffle=True, seed=42)
        t_load = time.time() - t_load0
        batch = next(iter(dl))
        input_ids, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        dtype = DTYPE_MAP[tcfg.precision]
        use_amp = tcfg.precision in ("bf16", "fp16")
        scaler = torch.amp.GradScaler("cuda", enabled=(tcfg.precision == "fp16"))
        model.train()

        # loss before step
        with torch.no_grad():
            if use_amp:
                with torch.autocast("cuda", dtype=dtype):
                    logits0, _ = model(input_ids, track_stats=False)
            else:
                logits0, _ = model(input_ids, track_stats=False)
            loss0 = F.cross_entropy(logits0.reshape(-1, model_cfg.vocab_size),
                                   targets.reshape(-1)).item()
        param_sum_before = sum(p.sum().item() for p in model.parameters())

        # one optimizer step with timing
        opt.zero_grad(set_to_none=True)
        t_f = time.time()
        if use_amp:
            with torch.autocast("cuda", dtype=dtype):
                logits, aux = model(input_ids, track_stats=False)
                loss = F.cross_entropy(logits.reshape(-1, model_cfg.vocab_size),
                                      targets.reshape(-1)) / tcfg.grad_accum_steps
            scaler.scale(loss).backward()
        else:
            logits, aux = model(input_ids, track_stats=False)
            loss = F.cross_entropy(logits.reshape(-1, model_cfg.vocab_size),
                                  targets.reshape(-1)) / tcfg.grad_accum_steps
            loss.backward()
        t_fwd_bwd = time.time() - t_f
        if use_amp:
            scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        t_o = time.time()
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        t_opt = time.time() - t_o
        param_sum_after = sum(p.sum().item() for p in model.parameters())

        finite = bool(torch.isfinite(loss).item() and torch.isfinite(grad_norm).item())
        params_changed = abs(param_sum_after - param_sum_before) > 1e-9
        peak_vram = torch.cuda.max_memory_allocated(device) / 1e9
        tokens = tcfg.batch_size * tcfg.seq_len
        tok_s = tokens / max(1e-9, t_fwd_bwd + t_opt)
        logger.metric(step=0, tokens_seen=tokens, loss=round(loss.item(), 6),
                      aux_loss=round(aux.item(), 6), lr=tcfg.lr,
                      step_time_s=round(t_fwd_bwd + t_opt, 4), tokens_per_s=round(tok_s, 2),
                      vram_gb=round(peak_vram, 3), grad_norm=round(grad_norm.item(), 4))
        logger.info(f"smoke: load={t_load:.2f}s fwd_bwd={t_fwd_bwd:.3f}s opt={t_opt:.3f}s "
                    f"loss0={loss0:.4f} loss={loss.item():.4f} grad_norm={grad_norm.item():.4f} "
                    f"params_changed={params_changed} finite={finite} peak_vram_gb={peak_vram:.2f} "
                    f"tok_s={tok_s:.1f}")
        ok = finite and params_changed
        logger.result("smoke", ok, f"finite={finite} params_changed={params_changed} "
                                   f"peak_vram_gb={peak_vram:.2f} tok_s={tok_s:.1f}")
        code = 0 if ok else 1
    except Exception:
        logger.error("smoke failed")
        logger.traceback("smoke")
        logger.result("smoke", False, "exception")
        code = 1
    return code


# ---------------------------------------------------------------------------
# Test 3 — dual-GPU DDP (real distributed code path)
# ---------------------------------------------------------------------------
def test_ddp(logger: PilotLogger, model_cfg, tcfg, base_config_path: str) -> int:
    ddp, rank, world, device = ddp_context()
    if not ddp:
        logger.result("ddp", False, "not launched under torchrun (RANK unset)", skipped=True,
                     skip_reason="launch with: HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 ...")
        return 0
    if world != 2:
        logger.error(f"expected world_size=2, got {world}", rank)
        logger.result("ddp", False, f"world_size={world}")
        return 1
    logger.info(f"ddp start rank={rank} device={device} precision={tcfg.precision}", rank)
    code = 0
    try:
        torch.manual_seed(42)  # identical init on all ranks
        model = MiniLLM(model_cfg).to(device)
        model.grad_checkpointing = tcfg.grad_checkpointing
        local_idx = int(str(device).split(":")[-1])
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_idx], broadcast_buffers=False)
        raw = model.module
        opt = torch.optim.AdamW(raw.parameters(), lr=tcfg.lr,
                               betas=(tcfg.beta1, tcfg.beta2), weight_decay=tcfg.weight_decay)
        # real data, disjoint slice per rank
        ds = MMapTextDataset(tcfg.train_bin, tcfg.seq_len)
        per_rank = len(ds) // world
        start = rank * per_rank * (tcfg.seq_len + 1)
        block = torch.from_numpy(ds.data[start:start + (tcfg.seq_len + 1)].copy()).to(torch.int64)
        x, t = block[:-1].unsqueeze(0).to(device), block[1:].unsqueeze(0).to(device)
        dtype = DTYPE_MAP[tcfg.precision]
        use_amp = tcfg.precision in ("bf16", "fp16")
        scaler = torch.amp.GradScaler("cuda", enabled=(tcfg.precision == "fp16"))
        raw.train()
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast("cuda", dtype=dtype):
                logits, aux = model(x, track_stats=False)
                loss = F.cross_entropy(logits.reshape(-1, model_cfg.vocab_size),
                                      t.reshape(-1)) / tcfg.grad_accum_steps
            scaler.scale(loss).backward()
        else:
            logits, aux = model(x, track_stats=False)
            loss = F.cross_entropy(logits.reshape(-1, model_cfg.vocab_size),
                                  t.reshape(-1)) / tcfg.grad_accum_steps
            loss.backward()
        # gradient sync check (after all-reduce, before clip)
        if use_amp:
            scaler.unscale_(opt)
        gnorm = _grad_norm(raw.parameters())
        # nccl backend only accepts CUDA tensors for collectives
        gnorm_dev = gnorm.to(device)
        gnorm_all = [torch.zeros_like(gnorm_dev) for _ in range(world)]
        dist.all_gather(gnorm_all, gnorm_dev)
        gnorm_all = [g.to("cpu") for g in gnorm_all]
        grad_sync = all(torch.allclose(gnorm_all[i], gnorm_all[0], atol=1e-2) for i in range(world))
        torch.nn.utils.clip_grad_norm_(raw.parameters(), tcfg.grad_clip)
        param_before = sum(p.sum().item() for p in raw.parameters())
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        param_after = sum(p.sum().item() for p in raw.parameters())
        # parameter sync check: all-reduce a checksum of params, must be equal on ranks
        checksum = torch.tensor([param_after], device=device)
        csum_all = [torch.zeros_like(checksum) for _ in range(world)]
        dist.all_gather(csum_all, checksum)
        param_sync = all(torch.allclose(csum_all[i], csum_all[0], atol=1e-3) for i in range(world))
        finite = bool(torch.isfinite(loss).item() and torch.isfinite(gnorm).item())
        logger.info(f"rank={rank} loss={loss.item():.4f} gnorm={gnorm.item():.4f} "
                    f"grad_sync={grad_sync} param_sync={param_sync} finite={finite} "
                    f"params_changed={abs(param_after-param_before)>1e-9}", rank)
        ok = grad_sync and param_sync and finite
        logger.result("ddp", ok, f"rank={rank} grad_sync={grad_sync} param_sync={param_sync} finite={finite}")
        code = 0 if ok else 1
    except Exception:
        logger.error(f"ddp failed rank={rank}")
        logger.traceback(f"ddp rank={rank}")
        logger.result("ddp", False, f"exception rank={rank}")
        code = 1
    finally:
        try:
            dist.barrier()
            dist.destroy_process_group()
            logger.info(f"ddp clean shutdown rank={rank}", rank)
        except Exception as e:
            logger.warn(f"ddp shutdown error rank={rank}: {e}", rank)
    return code


def _grad_norm(params) -> torch.Tensor:
    total = torch.tensor(0.0)
    for p in params:
        if p.grad is not None:
            total = total + p.grad.detach().float().norm(2).pow(2).to(total.device)
    return total.sqrt()


# ---------------------------------------------------------------------------
# Test 4 — short training pilot (real training path)
# ---------------------------------------------------------------------------
def _pilot_config(model_cfg, tcfg, rundir: str, total_steps: int,
                 resume_ckpt: str | None = None):
    """Build a pilot TrainConfig from the base config (pilot-only; the base
    config file is NOT modified)."""
    import copy
    p = copy.deepcopy(tcfg)
    p.total_steps = total_steps
    p.warmup_steps = min(p.warmup_steps, max(1, p.total_steps // 2))
    # Pilot-only: never validate mid-pilot — the full val set (3.88M tokens,
    # ~3791 blocks) takes 20-30 min and looks like a hang (and in DDP leaves
    # the other rank waiting at the broadcast collective). Validation is
    # covered by the dedicated 'validate' mode (Test 6).
    p.val_interval = 10**9
    # Checkpoint only at the end (the final checkpoint is always saved; the
    # resume test uses <prefix>_final.pt).
    p.ckpt_interval = total_steps
    p.log_interval = 1
    p.ckpt_dir = os.path.join(rundir, "checkpoint")
    p.log_dir = rundir
    p.resume = resume_ckpt
    return p


def test_pilot(logger: PilotLogger, model_cfg, tcfg, base_config_path: str,
              steps: int, resume_ckpt: str | None, extra_steps: int) -> int:
    ddp, rank, world, device = ddp_context()
    mode = "resume" if resume_ckpt else "pilot"
    # For resume, total_steps must be ckpt_step + extra_steps (read from ckpt).
    total_steps = steps
    if resume_ckpt:
        ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        ckpt_step = ck.get("step", 0)
        total_steps = ckpt_step + extra_steps
        logger.info(f"resume: ckpt_step={ckpt_step} -> total_steps={total_steps}", rank)
    logger.info(f"{mode} start rank={rank} world={world} device={device} "
                f"total_steps={total_steps} resume={resume_ckpt} "
                f"precision={tcfg.precision} grad_ckpt={tcfg.grad_checkpointing}", rank)
    code = 0
    try:
        ptcfg = _pilot_config(model_cfg, tcfg, logger.rundir, total_steps, resume_ckpt)
        logger.write_config_snapshot(model_cfg, ptcfg, base_config_path)
        set_seed(42)
        if device.type == "cuda":
            # fresh process: this is a no-op, called explicitly per spec so the
            # reported peaks are unambiguously this test's high-water marks
            torch.cuda.reset_peak_memory_stats(device)
        result = run_training(model_cfg, ptcfg, device, ddp=ddp, rank=rank, world=world)
        logger.info(f"{mode} done: stop_reason={result['stop_reason']} step={result['step']} "
                    f"tokens={result['tokens_seen']} best_val={result['best_val_loss']} "
                    f"ckpts={result['checkpoints_saved']}", rank)
        # parse the JSONL log that run_training wrote into the rundir
        _ingest_run_log(logger, ptcfg, result)
        ok = result["stop_reason"] in ("completed", "signal", "early_stopping", "checkpoint_error")
        if result["stop_reason"] == "nan_inf":
            ok = False
        logger.result(mode, ok, f"stop_reason={result['stop_reason']} step={result['step']} "
                               f"tokens={result['tokens_seen']}")
        code = 0 if ok else 1
    except Exception:
        logger.error(f"{mode} failed rank={rank}")
        logger.traceback(f"{mode} rank={rank}")
        logger.result(mode, False, f"exception rank={rank}")
        code = 1
    finally:
        # per-rank GPU memory report (GiB) — runs on success AND failure paths;
        # each rank reports its OWN device (cuda:<local_rank> under torchrun)
        if device.type == "cuda":
            try:
                props = torch.cuda.get_device_properties(device)
                logger.info(
                    f"mem rank={rank} local_rank={int(os.environ.get('LOCAL_RANK', 0))} "
                    f"gpu={props.name} total_vram_gib={props.total_memory / 2**30:.2f} "
                    f"peak_alloc_gib={torch.cuda.max_memory_allocated(device) / 2**30:.2f} "
                    f"peak_reserved_gib={torch.cuda.max_memory_reserved(device) / 2**30:.2f} "
                    f"cur_alloc_gib={torch.cuda.memory_allocated(device) / 2**30:.2f} "
                    f"cur_reserved_gib={torch.cuda.memory_reserved(device) / 2**30:.2f}", rank)
            except Exception as e:
                logger.warn(f"mem report failed rank={rank}: {type(e).__name__}: {e}", rank)
        # run_training already destroys the process group on the DDP path;
        # only clean up here if it is still alive (e.g. after an exception).
        if ddp and dist.is_initialized():
            try:
                dist.barrier()
                dist.destroy_process_group()
            except Exception as e:
                logger.warn(f"ddp shutdown error rank={rank}: {e}", rank)
    return code


def _ingest_run_log(logger: PilotLogger, tcfg, result: dict):
    """Convert run_training's JSONL (log_interval=1) into metrics.csv rows."""
    cfgname = os.path.basename(getattr(tcfg, "_config_name", "run")).replace(".yaml", "")
    jsonl = os.path.join(tcfg.log_dir, cfgname + ".jsonl")
    if not os.path.exists(jsonl):
        logger.warn(f"run log not found: {jsonl}")
        return
    for line in open(jsonl):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        if "loss" in e:
            logger.metric(step=e.get("step"), tokens_seen=e.get("tokens_seen"),
                         loss=e.get("loss"), aux_loss=e.get("aux"), lr=e.get("lr"),
                         step_time_s=e.get("step_time_s"), tokens_per_s=e.get("tok_s"),
                         vram_gb=e.get("vram_gb"), ram_gb=e.get("ram_gb"),
                         data_wait_s=e.get("data_wait_s"))
        if "val_loss" in e:
            logger.event("val", step=e.get("step"), val_loss=e.get("val_loss"),
                        val_ppl=e.get("val_ppl"))


# ---------------------------------------------------------------------------
# Test 6 — validation on real val data
# ---------------------------------------------------------------------------
def test_validate(logger: PilotLogger, model_cfg, tcfg, base_config_path: str,
                 ckpt: str | None) -> int:
    device = torch.device("cuda:0")
    logger.info(f"validate start device={device} ckpt={ckpt} precision={tcfg.precision}")
    code = 0
    try:
        torch.manual_seed(42)
        model = MiniLLM(model_cfg).to(device)
        if ckpt:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            logger.info(f"loaded checkpoint {ckpt}")
        val_ds = MMapTextDataset(tcfg.val_bin, tcfg.seq_len)
        val_dl = make_dataloader(val_ds, tcfg.batch_size, shuffle=False, seed=0)
        # snapshot MoE stats before (must be unchanged; compute_val_loss uses track_stats=False)
        moe_before = _moe_stats(model)
        model.train()  # ensure we start in train mode; compute_val_loss toggles to eval
        val_loss = model.compute_val_loss(val_dl, device, precision=tcfg.precision)
        moe_after = _moe_stats(model)
        finite = math.isfinite(val_loss)
        mode_restored = model.training  # compute_val_loss ends with self.train()
        moe_unchanged = moe_before == moe_after
        logger.info(f"validate: val_loss={val_loss:.4f} finite={finite} "
                    f"mode_restored_to_train={mode_restored} moe_unchanged={moe_unchanged}")
        ok = finite and mode_restored and moe_unchanged
        logger.result("validate", ok, f"val_loss={val_loss:.4f} finite={finite} "
                                     f"mode_restored={mode_restored} moe_unchanged={moe_unchanged}")
        code = 0 if ok else 1
    except Exception:
        logger.error("validate failed")
        logger.traceback("validate")
        logger.result("validate", False, "exception")
        code = 1
    return code


def _moe_stats(model) -> dict:
    out = {}
    for i, block in enumerate(model.blocks):
        ffn = block.ffn
        if hasattr(ffn, "expert_token_counts"):
            out[f"layer{i}"] = {
                "counts": ffn.expert_token_counts.detach().cpu().tolist(),
                "total": ffn.total_routed_tokens.item(),
                "entropy_sum": ffn.entropy_sum.item(),
                "entropy_count": ffn.entropy_count.item(),
            }
    return out


# ---------------------------------------------------------------------------
# Phase E — bounded batch-size probe
# ---------------------------------------------------------------------------
def test_probe(logger: PilotLogger, model_cfg, tcfg, base_config_path: str,
               batches: list[int]) -> int:
    device = torch.device("cuda:0")
    code = 0
    for bs in batches:
        label = f"probe_bs{bs}"
        logger.info(f"{label} start batch={bs} seq={tcfg.seq_len} "
                   f"precision={tcfg.precision} grad_ckpt={tcfg.grad_checkpointing}")
        try:
            import copy
            ptcfg = copy.deepcopy(tcfg)
            ptcfg.batch_size = bs
            ptcfg.total_steps = 18  # 3 warmup + 15 measured
            ptcfg.warmup_steps = 3
            ptcfg.val_interval = 1000
            ptcfg.ckpt_interval = 1000
            ptcfg.log_interval = 1
            ptcfg.ckpt_dir = os.path.join(logger.rundir, "checkpoint")
            ptcfg.log_dir = logger.rundir
            ptcfg.resume = None
            ptcfg._config_name = f"probe_bs{bs}"  # unique JSONL per candidate
            torch.manual_seed(42)
            result = run_training(model_cfg, ptcfg, device, ddp=False, rank=0, world=1)
            peak = torch.cuda.max_memory_allocated(device) / 1e9
            logger.info(f"{label} done stop_reason={result['stop_reason']} "
                       f"peak_vram_gb={peak:.2f}")
            logger.event("probe", batch_size=bs, stop_reason=result["stop_reason"],
                        peak_vram_gb=round(peak, 3))
            # parse per-step metrics for this probe
            _ingest_run_log_probe(logger, ptcfg, bs)
            ok = result["stop_reason"] == "completed"
            logger.result(label, ok, f"stop_reason={result['stop_reason']} "
                                    f"peak_vram_gb={peak:.2f}")
            if not ok:
                code = 1
        except Exception as e:
            is_oom = "out of memory" in str(e).lower() or "OutOfMemory" in str(e)
            logger.error(f"{label} failed (oom={is_oom}): {type(e).__name__}: {str(e)[:200]}")
            logger.traceback(f"{label}")
            logger.event("probe", batch_size=bs, error=f"{type(e).__name__}", oom=is_oom)
            logger.result(label, False, f"exception oom={is_oom}")
            code = 1
            # do NOT retry the same candidate; clean up
            torch.cuda.empty_cache()
    return code


def _ingest_run_log_probe(logger: PilotLogger, tcfg, bs: int):
    cfgname = os.path.basename(getattr(tcfg, "_config_name", "run")).replace(".yaml", "")
    jsonl = os.path.join(tcfg.log_dir, cfgname + ".jsonl")
    if not os.path.exists(jsonl):
        return
    times = []
    for line in open(jsonl):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if "loss" in e and e.get("step", 0) > 3:  # measured steps only
            times.append(e.get("step_time_s", 0.0))
            logger.metric(step=e.get("step"), tokens_seen=e.get("tokens_seen"),
                         loss=e.get("loss"), aux_loss=e.get("aux"), lr=e.get("lr"),
                         step_time_s=e.get("step_time_s"), tokens_per_s=e.get("tok_s"),
                         vram_gb=e.get("vram_gb"))
    if times:
        logger.event("probe_stats", batch_size=bs, n_measured=len(times),
                     median_step_s=round(sorted(times)[len(times)//2], 4),
                     mean_step_s=round(sum(times)/len(times), 4),
                     p95_step_s=round(sorted(times)[max(0, int(len(times)*0.95)-1)], 4))


# ---------------------------------------------------------------------------
# selftest — exercise logging without a GPU
# ---------------------------------------------------------------------------
def test_selftest(logger: PilotLogger) -> int:
    logger.info("selftest: exercising logging pipeline (no GPU)")
    logger.metric(step=0, tokens_seen=1024, loss=4.5, aux_loss=0.01, lr=1e-4,
                  step_time_s=0.1, tokens_per_s=10240.0, vram_gb=1.0,
                  grad_norm=1.0, data_wait_s=0.01)
    logger.event("selftest_event", value=42)
    logger.warn("selftest: a warning")
    try:
        raise RuntimeError("selftest: simulated error")
    except RuntimeError:
        logger.traceback("selftest simulated error")
    logger.result("selftest", True, "logging pipeline exercised")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="GPU validation pilot (reuses the real training path)")
    ap.add_argument("--mode", choices=["selftest", "identity", "smoke", "ddp", "pilot",
                                       "resume", "validate", "probe"], required=True)
    ap.add_argument("--config", default="config/dense_129m.yaml")
    ap.add_argument("--rundir", default=None)
    ap.add_argument("--steps", type=int, default=120, help="pilot optimizer steps")
    ap.add_argument("--resume-ckpt", default=None, help="checkpoint to resume from (resume mode)")
    ap.add_argument("--extra-steps", type=int, default=10, help="extra steps after resume")
    ap.add_argument("--batches", default="4,2,8",
                   help="probe candidate batch sizes (129M: 4=current ~7.2GB, "
                        "2=safety margin ~4.6GB, 8=upper ~12.3GB; 12 is OOM risk)")
    ap.add_argument("--batch-size", type=int, default=None,
                   help="pilot-only override of the config batch size "
                        "(default: config value; the YAML file is not modified)")
    args = ap.parse_args()

    run_id = time.strftime("gpu-pilot-%Y%m%d-%H%M%S")
    rundir = args.rundir or os.path.join(_ROOT, "test-results", run_id)
    logger = PilotLogger(rundir, run_id)

    # signal handling: on Ctrl+C / SIGTERM, write a final summary if possible
    def _sig(signum, frame):
        logger.warn(f"signal {signum} received — writing final summary")
        logger.finish(130)
        sys.exit(130)
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    exit_code = 0
    try:
        if args.mode == "selftest":
            exit_code = test_selftest(logger)
        else:
            model_cfg, tcfg = load_config(args.config)
            tcfg._config_name = os.path.basename(args.config)
            if args.batch_size is not None:
                logger.info(f"batch-size override: {tcfg.batch_size} -> {args.batch_size} "
                           f"(pilot-only; config file untouched)")
                tcfg.batch_size = args.batch_size
            env = env_snapshot(rundir, args.config, model_cfg, tcfg)
            logger.write_environment(env)
            logger.set_training_plan(env.get("training_plan"))
            logger.event("start", mode=args.mode, config=args.config,
                        torch=env["torch"], hip=env["hip"],
                        cuda_device_count=env["cuda_device_count"])
            if args.mode == "identity":
                exit_code = test_identity(logger, args.config)
            elif args.mode == "smoke":
                exit_code = test_smoke(logger, model_cfg, tcfg, args.config)
            elif args.mode == "ddp":
                exit_code = test_ddp(logger, model_cfg, tcfg, args.config)
            elif args.mode == "pilot":
                exit_code = test_pilot(logger, model_cfg, tcfg, args.config, args.steps, None, 0)
            elif args.mode == "resume":
                if not args.resume_ckpt:
                    logger.error("resume mode requires --resume-ckpt")
                    exit_code = 1
                else:
                    exit_code = test_pilot(logger, model_cfg, tcfg, args.config,
                                          0, args.resume_ckpt, args.extra_steps)
            elif args.mode == "validate":
                exit_code = test_validate(logger, model_cfg, tcfg, args.config, args.resume_ckpt)
            elif args.mode == "probe":
                batches = [int(x) for x in args.batches.split(",") if x.strip()]
                exit_code = test_probe(logger, model_cfg, tcfg, args.config, batches)
    except Exception:
        logger.error("unhandled top-level exception")
        logger.traceback("top-level")
        exit_code = 1
    finally:
        logger.finish(exit_code)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
