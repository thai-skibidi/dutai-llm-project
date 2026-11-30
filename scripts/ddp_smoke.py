"""Multi-GPU (DDP) smoke test: one real training step on both RX 9060 XT.

Checks:
  1. DDP init + identical model init across ranks (same seed).
  2. forward + backward + optimizer step on each rank's dGPU.
  3. gradient all-reduce sync (grad norms must match across ranks).
  4. loss/grad finiteness, per-GPU VRAM.

Launch (from /workspace):
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_smoke.py

Writes results/benchmark/ddp_smoke.json. No checkpoint is created, no data modified.
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

# bootstrap (script mode)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import ModelConfig  # noqa: E402
from src.data.dataset import MMapTextDataset  # noqa: E402
from src.model.model import MiniLLM  # noqa: E402


def raw_weight_sum(model) -> float:
    """Sum of all raw parameter values (verifies the optimizer step changed weights)."""
    m = model.module if hasattr(model, "module") else model
    with torch.no_grad():
        return sum(p.sum().item() for p in m.parameters())


def grad_norm_of(params) -> float:
    """Total L2 norm of all parameter gradients.

    Computed manually because torch.nn.utils.get_grad_norm is not available
    in this PyTorch build (2.15). Call AFTER backward (DDP all-reduce done)
    and BEFORE clip_grad_norm_ so the norm reflects the true synced gradients.
    """
    total = 0.0
    for p in params:
        g = p.grad
        if g is not None:
            total += g.detach().float().norm(2).item() ** 2
    return math.sqrt(total)


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    # identical init on all ranks (DDP requirement)
    torch.manual_seed(42)
    cfg = ModelConfig()  # dense 75.5M
    model = MiniLLM(cfg).to(dev)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # one local batch (disjoint slice per rank)
    # MiniLLM contract: input_ids (B, S) -> logits (B, S, V)  [see tests/test_model.py]
    # train.py uses a DataLoader which returns (B, S) batches — same shape here.
    ds = MMapTextDataset("data/tokenized/train.bin", seq_len=1024)
    per_rank_blocks = len(ds) // world
    start = rank * per_rank_blocks * 1025
    block = torch.from_numpy(ds.data[start : start + 1025].copy()).to(torch.int64)
    # unsqueeze(0): (1025,) -> (1, 1025)  [batch dim = 1]
    x, t = block[:-1].unsqueeze(0).to(dev), block[1:].unsqueeze(0).to(dev)
    assert x.shape == (1, 1024) and t.shape == (1, 1024), f"bad input shape {x.shape}"

    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    logits, _ = model(x)
    assert logits.shape[:2] == t.shape, f"shape mismatch {logits.shape} vs {t.shape}"
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), t.reshape(-1))
    loss.backward()
    # grad norm AFTER all-reduce (backward complete), BEFORE clipping
    grad_norm = grad_norm_of(model.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # verify the optimizer step actually changes the parameters
    param_before = raw_weight_sum(model)
    opt.step()
    param_after = raw_weight_sum(model)
    t1.record()
    torch.cuda.synchronize(dev)

    results = {
        "rank": rank,
        "gpu": torch.cuda.get_device_name(dev),
        "loss": loss.item(),
        "loss_finite": loss.isfinite().item(),
        "grad_norm": grad_norm,
        "grad_finite": math.isfinite(grad_norm),
        "optimizer_step_applied": param_before != param_after,
        "step_time_ms": t0.elapsed_time(t1),
        "vram_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
    }

    objs: list = [None] * world
    dist.all_gather_object(objs, results)
    if rank == 0:
        os.makedirs("results/benchmark", exist_ok=True)
        with open("results/benchmark/ddp_smoke.json", "w") as f:
            json.dump(objs, f, indent=2)
        print(json.dumps(objs, indent=2))
        norms = [o["grad_norm"] for o in objs]
        grad_sync = all(abs(n - norms[0]) < 1e-2 for n in norms)
        loss_ok = all(o["loss_finite"] and o["grad_finite"] for o in objs)
        opt_ok = all(o["optimizer_step_applied"] for o in objs)
        print(f"DDP SMOKE: grad_sync={'OK' if grad_sync else 'MISMATCH'} {norms} | "
              f"loss_finite={loss_ok} | optimizer_step_applied={opt_ok} | "
              f"losses={[o['loss'] for o in objs]}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
