"""INT8 weight-only quantization (symmetric, per-channel).

Method (per 2D weight tensor W of shape (out, in)):
  scale[c] = max(|W[c, :]|) / 127          (per output channel c)
  Q[c, :] = round(W[c, :] / scale[c]).clamp(-127, 127).int8
  Dequant: W_hat[c, :] = Q[c, :] * scale[c]

  - Symmetric: zero_point = 0 (no offset).
  - Per-channel: one scale per output row (channel).
  - Max quantization error per element: scale[c]/2 = max(|W[c]|)/254.

Scope:
  - Quantized: all 2D `*.weight` tensors (Linear projections + embedding).
  - NOT quantized: 1D tensors (RMSNorm gamma) — kept in original dtype.

Three inference modes (DISTINCT — do not conflate):
  1. storage-only: int8 file -> dequantize to bf16/fp32 -> normal inference.
     Benefit: storage/transfer compression (~1/4). NO VRAM/compute benefit.
  2. vram-resident: int8 weights kept in VRAM, dequantized per-layer per-forward.
     Benefit: VRAM reduction (~1/4 for weights). Cost: dequant overhead
     (typically SLOWER than bf16 inference).
  3. int8-compute: NOT AVAILABLE on gfx1200 (no INT8 GEMM kernel in ROCm 10.2)
     -> do NOT claim compute speedup.

Save format (torch.save dict):
  'quant':      {name: int8 tensor (out, in)}
  'scales':     {name: float32 tensor (out,)}
  'passthrough':{name: original tensor (1D norm gammas)}
  'metadata':   {method, source, date, per-tensor: {shape, max_abs, scale_max}}
"""
from __future__ import annotations

import datetime
import os
import sys

import torch

# Bootstrap: works both as `python3 src/quant/quantize.py` and `python3 -m src.quant.quantize`
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def quantize_weight(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel symmetric INT8. Returns (Q int8 (out,in), scales fp32 (out,))."""
    W = W.detach().float()
    max_abs = W.abs().amax(dim=1)  # (out,)
    scale = (max_abs / 127.0).clamp(min=1e-12)  # avoid div-by-zero for all-zero rows
    Q = torch.round(W / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return Q, scale


def dequantize_weight(Q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """W_hat = Q * scale (per channel). Returns float32."""
    return Q.float() * scales.unsqueeze(1)


def _is_quantizable(name: str, t: torch.Tensor) -> bool:
    return t.ndim == 2 and name.endswith(".weight")


def quantize_state_dict(
    sd: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Quantize all 2D *.weight tensors; keep 1D (norm gammas) as passthrough."""
    quant: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    passthrough: dict[str, torch.Tensor] = {}
    per_tensor: dict[str, dict] = {}
    for name, t in sd.items():
        if _is_quantizable(name, t):
            Q, s = quantize_weight(t)
            quant[name] = Q
            scales[name] = s
            per_tensor[name] = {
                "shape": list(t.shape),
                "max_abs": float(t.abs().amax().item()),
                "scale_max": float(s.max().item()),
            }
        else:
            passthrough[name] = t
    metadata = {
        "method": "int8-symmetric-per-channel-weight-only",
        "date": datetime.datetime.now().isoformat(),
        "n_quantized": len(quant),
        "n_passthrough": len(passthrough),
        "per_tensor": per_tensor,
    }
    return quant, scales, passthrough, metadata


def dequantize_state_dict(
    quant: dict[str, torch.Tensor],
    scales: dict[str, torch.Tensor],
    passthrough: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rebuild a float32 state dict from quantized + passthrough tensors."""
    sd: dict[str, torch.Tensor] = {}
    for name in quant:
        sd[name] = dequantize_weight(quant[name], scales[name])
    for name, t in passthrough.items():
        sd[name] = t
    return sd


def save_quantized(
    path: str,
    quant: dict[str, torch.Tensor],
    scales: dict[str, torch.Tensor],
    passthrough: dict[str, torch.Tensor],
    metadata: dict,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {"quant": quant, "scales": scales, "passthrough": passthrough, "metadata": metadata},
        path,
    )


def load_quantized(path: str) -> tuple[dict, dict, dict, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["quant"], obj["scales"], obj["passthrough"], obj["metadata"]


def measure_size(sd: dict[str, torch.Tensor]) -> tuple[int, dict[str, int]]:
    """Total bytes + per-tensor bytes (element_size * numel)."""
    per = {name: t.numel() * t.element_size() for name, t in sd.items()}
    return sum(per.values()), per


def quantize_checkpoint(ckpt_path: str, out_path: str) -> dict:
    """Full pipeline: load checkpoint -> quantize -> measure -> error -> save.

    Returns a report dict (sizes, per-tensor error, total error).
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    quant, scales, passthrough, metadata = quantize_state_dict(sd)
    metadata["source"] = ckpt_path

    # Error metrics (per tensor + total)
    deq = dequantize_state_dict(quant, scales, passthrough)
    per_err: dict[str, dict] = {}
    all_diff: list[torch.Tensor] = []
    for name in quant:
        d = (sd[name].float() - deq[name]).abs()
        per_err[name] = {
            "max": float(d.amax().item()),
            "mean": float(d.mean().item()),
            "rel_max": float(d.amax().item() / max(1e-12, float(sd[name].abs().amax().item()))),
        }
        all_diff.append(d)
    all_d = torch.cat([d.flatten() for d in all_diff])
    report = {
        "source": ckpt_path,
        "out": out_path,
        "n_quantized": len(quant),
        "n_passthrough": len(passthrough),
        "orig_size_bytes": measure_size(sd)[0],
        "quant_size_bytes": (
            sum(t.numel() * t.element_size() for t in quant.values())
            + sum(t.numel() * t.element_size() for t in scales.values())
            + sum(t.numel() * t.element_size() for t in passthrough.values())
        ),
        "per_tensor_error": per_err,
        "total_max_err": float(all_d.amax().item()),
        "total_mean_err": float(all_d.mean().item()),
    }
    report["size_ratio"] = report["quant_size_bytes"] / report["orig_size_bytes"]
    save_quantized(out_path, quant, scales, passthrough, metadata)
    return report


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = quantize_checkpoint(args.ckpt, args.out)
    rep_out = {k: v for k, v in rep.items() if k != "per_tensor_error"}
    print(json.dumps(rep_out, indent=2))
    print(f"WROTE {args.out}")
