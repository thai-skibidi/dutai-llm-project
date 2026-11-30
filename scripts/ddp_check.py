"""Distributed communication test on the two RX 9060 XT (no training, no data modification).

Checks (real RCCL, not just device_count):
  1. init_process_group("nccl") across 2 processes.
  2. matmul + backward on each rank's dGPU.
  3. all_reduce correctness (sum of rank values) + timing.
  4. P2P capability between the two dGPUs (informational — NOT assumed).
  5. iGPU exclusion check (only 2 visible devices when HIP_VISIBLE_DEVICES=0,1).

Launch (from /workspace):
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_check.py

Writes results/benchmark/ddp_check.json (aggregated, rank 0).
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    results = {
        "rank": rank,
        "world": world,
        "local_rank": local_rank,
        "gpu_name": torch.cuda.get_device_name(dev),
        "visible_devices": torch.cuda.device_count(),
        "env": {
            k: os.environ.get(k)
            for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
            if os.environ.get(k)
        },
    }

    # 1. matmul + backward on this rank's GPU
    x = torch.randn(1024, 1024, device=dev, requires_grad=True)
    (x @ x).sum().backward()
    torch.cuda.synchronize(dev)
    results["matmul_backward"] = "ok"

    # 2. all_reduce correctness (rank r contributes r+1; expected sum = world*(world+1)/2)
    t0 = time.time()
    t = torch.ones(1024 * 1024, device=dev) * (rank + 1)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    dt = time.time() - t0
    expected = world * (world + 1) / 2
    results["all_reduce"] = "ok" if bool(torch.allclose(t, torch.full_like(t, expected))) else "FAIL"
    results["all_reduce_time_s"] = round(dt, 4)

    # 3. P2P capability (informational only — DDP works over PCIe without P2P)
    try:
        results["p2p_0_1"] = bool(torch.cuda.can_device_access_peer(0, 1))
    except Exception as e:
        results["p2p_0_1"] = f"n/a: {str(e)[:100]}"

    # 4. aggregate
    dist.barrier()
    objs: list = [None] * world
    dist.all_gather_object(objs, results)
    if rank == 0:
        os.makedirs("results/benchmark", exist_ok=True)
        with open("results/benchmark/ddp_check.json", "w") as f:
            json.dump(objs, f, indent=2)
        print(json.dumps(objs, indent=2))
        ok = (
            all(o["all_reduce"] == "ok" for o in objs)
            and all(o["matmul_backward"] == "ok" for o in objs)
            and all(o["visible_devices"] == 2 for o in objs)
        )
        print(f"DDP CHECK: {'PASS' if ok else 'FAIL'} "
              f"(all_reduce ok on {sum(o['all_reduce'] == 'ok' for o in objs)}/{world} ranks, "
              f"P2P: {objs[0].get('p2p_0_1')})")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
