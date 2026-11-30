"""GPU detection + VRAM pre-check for the pilot.

Checks (no training, no data modification):
  1. PyTorch sees the expected devices (2x RX 9060 XT dGPU + optional iGPU).
  2. matmul + backward works on each device.
  3. Free VRAM per device (torch + rocm-smi cross-check).

Writes results/benchmark/gpu_check.json.
Exit code: 0 if at least 2 dGPUs are healthy, 1 otherwise.

Usage:  python3 scripts/gpu_check.py [--min-free-gb 8]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import torch


def rocm_smi_bus() -> dict[int, str]:
    """Map ROCm GPU index -> PCI Bus ID via `rocm-smi --showbus`."""
    try:
        out = subprocess.run(
            ["rocm-smi", "--showbus"], capture_output=True, text=True, timeout=30
        ).stdout
        buses: dict[int, str] = {}
        for line in out.splitlines():
            if "GPU[" in line and "PCI Bus" in line:
                idx = int(line.split("GPU[")[1].split("]")[0])
                # the bus id itself contains colons (0000:03:00.0) -> split on the label
                m = line.split("PCI Bus:")
                if len(m) > 1:
                    buses[idx] = m[1].strip()
        return buses
    except Exception:
        return {}


def rocm_smi_vram() -> list[dict]:
    try:
        out = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram"], capture_output=True, text=True, timeout=30
        ).stdout
        rows = []
        cur = None
        for line in out.splitlines():
            if "GPU[" in line and "Total Memory" in line and "Used" not in line:
                idx = int(line.split("GPU[")[1].split("]")[0])
                cur = {"gpu": idx, "total_gb": int(line.split(":")[-1].strip()) / 1e9}
                rows.append(cur)
            elif cur is not None and "Used Memory" in line:
                cur["used_gb"] = int(line.split(":")[-1].strip()) / 1e9
                cur["free_gb"] = round(cur["total_gb"] - cur["used_gb"], 2)
                cur = None
        return rows
    except Exception as e:
        return [{"error": str(e)[:200]}]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    args = ap.parse_args()

    out_dir = "results/benchmark"
    os.makedirs(out_dir, exist_ok=True)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
        "rocm_smi": rocm_smi_vram(),
        "pci_bus_ids": rocm_smi_bus(),
        "gpu_limiting_env_vars": {
            k: os.environ.get(k)
            for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
            if os.environ.get(k)
        },
    }

    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        entry = {
            "index": i,
            "name": p.name,
            "cus": p.multi_processor_count,
            "vram_total_gb": round(p.total_memory / 1e9, 2),
            "vram_free_gb": round(free / 1e9, 2),
            "vram_used_gb": round((total - free) / 1e9, 2),
            "is_dgpu": "Radeon RX" in p.name,
        }
        try:
            x = torch.randn(512, 512, device=f"cuda:{i}", requires_grad=True)
            (x @ x).sum().backward()
            torch.cuda.synchronize(i)
            entry["matmul_backward"] = "ok"
        except Exception as e:
            entry["matmul_backward"] = f"FAIL: {str(e)[:200]}"
        report["devices"].append(entry)

    dgpus = [d for d in report["devices"] if d["is_dgpu"]]
    report["ndgpu"] = len(dgpus)
    report["min_free_vram_gb"] = min((d["vram_free_gb"] for d in dgpus), default=0.0)
    report["ok"] = (
        report["cuda_available"]
        and len(dgpus) >= 2
        and all(d["matmul_backward"] == "ok" for d in dgpus)
    )
    report["vram_sufficient_for_pilot"] = report["min_free_vram_gb"] >= args.min_free_gb

    path = os.path.join(out_dir, "gpu_check.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"gpu_check: {'OK' if report['ok'] else 'FAILED'} "
          f"(min free VRAM {report['min_free_vram_gb']:.2f} GB, "
          f"threshold {args.min_free_gb} GB)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
