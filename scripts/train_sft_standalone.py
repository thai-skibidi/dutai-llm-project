#!/usr/bin/env python3
"""Standalone SFT trainer — minimal, independent, step-by-step.

Design goals:
  1. Load pretrained weights directly from dense_129m_lc4096_final.pt.
  2. Create a fresh AdamW optimizer (no resume logic).
  3. Use the existing SFTDataset with prompt masking and response/EOS targets.
  4. Minimal training loop with clear diagnostics at each step.
  5. Print per-micro-batch loss, total loss, logits finiteness, gradient
     finiteness, gradient norm, and optimizer update confirmation.
  6. Stop immediately on NaN/Inf without saving a bad checkpoint.
  7. Default to FP32 (no autocast) to rule out mixed precision issues.
     Optionally support BF16 for later.
  8. Save to a NEW checkpoint path (checkpoints/sft_standalone_20261129.pt).

Usage:
  # FP32 (default, to rule out mixed precision):
  python3 scripts/train_sft_standalone.py --precision fp32

  # BF16 (after FP32 is confirmed stable):
  python3 scripts/train_sft_standalone.py --precision bf16

Exit codes:
  0 = training completed successfully
  1 = NaN/Inf detected (training stopped, no checkpoint saved)
  2 = configuration error
"""
import argparse
import contextlib
import os
import sys
import time

import torch
import torch.nn.functional as F

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config
from src.data.sft_dataset import SFTDataset, make_sft_dataloader
from src.model.model import MiniLLM

import src.model.attention as attn_module


def check_finite(name: str, tensor: torch.Tensor) -> bool:
    """Check if a tensor is finite. Print details if not."""
    if torch.isfinite(tensor).all():
        return True
    n_nan = torch.isnan(tensor).sum().item()
    n_inf = torch.isinf(tensor).sum().item()
    print(f"  [FAIL] {name}: NaN={n_nan}, Inf={n_inf}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone SFT trainer")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                        help="Precision: fp32 (default, to rule out mixed precision) or bf16")
    parser.add_argument("--steps", type=int, default=100,
                        help="Number of SFT steps (default: 100)")
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="Learning rate (default: 1e-5)")
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/sft_standalone_20261129.pt",
                        help="Output checkpoint path (must be a NEW path)")
    args = parser.parse_args()

    print("=== Standalone SFT Trainer ===")
    print(f"  Precision: {args.precision}")
    print(f"  Steps: {args.steps}")
    print(f"  LR: {args.lr}")
    print(f"  Checkpoint: {args.checkpoint}")

    # ---- 0. Check the output checkpoint path (must be NEW) ----
    if os.path.exists(args.checkpoint):
        print(f"  [ERROR] Checkpoint path already exists: {args.checkpoint}")
        print(f"  [ERROR] Refusing to overwrite an existing checkpoint.")
        sys.exit(2)

    # ---- 1. Load the config and the ORIGINAL pretrained checkpoint ----
    print("\n=== Loading config and ORIGINAL pretrained checkpoint ===")
    mcfg, tcfg = load_config("config/dense_129m_lc4096_sft.yaml")
    print(f"  Model: {mcfg.n_layers} layers, {mcfg.d_model} hidden, "
          f"{mcfg.n_heads} heads, {mcfg.vocab_size} vocab")
    print(f"  SFT: seq_len={tcfg.seq_len}, batch_size={tcfg.batch_size}, "
          f"grad_accum_steps={tcfg.grad_accum_steps}")

    ck = torch.load("checkpoints/dense_129m_lc4096_final.pt",
                   map_location="cpu", weights_only=False)
    print(f"  Pretrained checkpoint: step={ck['step']}, "
          f"tokens={ck['tokens_processed']}")

    # Check the pretrained weights are finite
    n_nan = sum(1 for p in ck["model"].values() if torch.isnan(p).any())
    n_inf = sum(1 for p in ck["model"].values() if torch.isinf(p).any())
    if n_nan > 0 or n_inf > 0:
        print(f"  [ERROR] Pretrained checkpoint has NaN/Inf weights "
              f"(NaN={n_nan}, Inf={n_inf})")
        sys.exit(2)
    print(f"  Pretrained weights: finite (NaN={n_nan}, Inf={n_inf})")

    # ---- 2. Load the model ----
    print("\n=== Loading model ===")
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    model.train()
    print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

    # ---- 3. Create a FRESH optimizer ----
    print("\n=== Creating fresh optimizer ===")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(tcfg.beta1, tcfg.beta2),
        weight_decay=tcfg.weight_decay,
    )
    print(f"  Optimizer: AdamW, lr={args.lr}, "
          f"betas=({tcfg.beta1}, {tcfg.beta2}), wd={tcfg.weight_decay}")

    # ---- 4. Load the dataset and create the dataloader ----
    print("\n=== Loading dataset and creating dataloader ===")
    ds = SFTDataset(tcfg.train_bin, tcfg.sft_meta, tcfg.seq_len)
    print(f"  Dataset: {len(ds)} samples")
    gen = torch.Generator().manual_seed(42)
    dl = make_sft_dataloader(ds, batch_size=tcfg.batch_size, shuffle=True,
                             seed=42, generator=gen)
    print(f"  Dataloader: batch_size={tcfg.batch_size}, shuffle=True, seed=42")

    # ---- 5. Move to device ----
    print("\n=== Moving to device ===")
    if args.precision == "bf16":
        if not torch.cuda.is_available():
            print("  [ERROR] BF16 requires a GPU, but CUDA is not available.")
            sys.exit(2)
        vram_free = torch.cuda.mem_get_info()[0] / 1e9
        if vram_free < 4.0:
            print(f"  [ERROR] Insufficient VRAM ({vram_free:.2f} GB < 4.0 GB)")
            sys.exit(2)
        device = torch.device("cuda:0")
        model.to(device)
        print(f"  Device: {device} (VRAM free: {vram_free:.2f} GB)")
    else:
        device = torch.device("cpu")
        # Monkey-patch the attention to use the MATH backend on CPU.
        # The model's attention uses F.scaled_dot_product_attention with
        # is_causal=True, which requires a GPU backend (EFFICIENT_ATTENTION).
        # On CPU, we replace the sdpa_kernel context manager with a no-op so
        # SDPA falls back to the MATH backend (which works on CPU).
        if hasattr(attn_module, "sdpa_kernel"):
            attn_module.sdpa_kernel = lambda *a, **kw: contextlib.nullcontext()
            print("  [INFO] Monkey-patched sdpa_kernel (MATH backend on CPU)")
        print(f"  Device: {device} (FP32, no autocast)")

    # ---- 6. Training loop ----
    print(f"\n=== Training loop ({args.steps} steps) ===")
    use_amp = (args.precision == "bf16")
    step = 0
    it = iter(dl)

    for step in range(1, args.steps + 1):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        aux_sum = torch.zeros((), device=device)
        non_finite = False

        # ---- Gradient accumulation over micro-batches ----
        for micro in range(tcfg.grad_accum_steps):
            try:
                input_ids, targets, prompt_length, valid_length = next(it)
            except StopIteration:
                it = iter(dl)
                input_ids, targets, prompt_length, valid_length = next(it)

            input_ids = input_ids.to(device)
            targets = targets.to(device)

            # Build labels with prompt masking and padding masking
            labels = targets.clone()
            for i in range(input_ids.shape[0]):
                p = prompt_length[i].item()
                v = valid_length[i].item()
                if p - 1 > 0:
                    labels[i, :p - 1] = -100
                if v - 1 < labels.shape[1]:
                    labels[i, v - 1:] = -100

            # ---- Forward pass ----
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, aux = model(input_ids)
            else:
                logits, aux = model(input_ids)

            # Check logits finiteness
            if not check_finite(f"Step {step}, micro {micro}: logits", logits):
                non_finite = True
                break

            # ---- Cross-entropy loss (FP32 for numerical stability) ----
            ce = F.cross_entropy(
                logits.float().reshape(-1, mcfg.vocab_size),
                labels.reshape(-1),
                ignore_index=-100
            )

            # Check CE finiteness
            if not check_finite(f"Step {step}, micro {micro}: CE", ce):
                non_finite = True
                break

            # Check aux finiteness
            if not check_finite(f"Step {step}, micro {micro}: aux", aux):
                non_finite = True
                break

            # Accumulate loss
            loss_sum = loss_sum + ce / tcfg.grad_accum_steps
            aux_sum = aux_sum + aux / tcfg.grad_accum_steps

            # Print per-micro-batch diagnostics
            if torch.isfinite(ce):
                print(f"  Step {step}, micro {micro}: "
                      f"ce={ce.item():.4f}, aux={aux.item():.4f}, "
                      f"logits min={logits.min().item():.2f}, "
                      f"logits max={logits.max().item():.2f}")

        if non_finite:
            print(f"\n  [FAIL] Step {step}: NaN/Inf detected in forward/loss. "
                  f"Stopping. No checkpoint saved.")
            sys.exit(1)

        # ---- Total loss ----
        loss = loss_sum + aux_sum
        if not check_finite(f"Step {step}: total loss", loss):
            print(f"\n  [FAIL] Step {step}: NaN/Inf in total loss. "
                  f"Stopping. No checkpoint saved.")
            sys.exit(1)

        # ---- Backward ----
        loss.backward()

        # ---- Check gradient finiteness ----
        grad_norm_sq = torch.zeros((), device=device)
        for p in model.parameters():
            if p.grad is not None:
                if not check_finite(f"Step {step}: gradient of {p.shape}", p.grad):
                    print(f"\n  [FAIL] Step {step}: NaN/Inf in gradients. "
                          f"Stopping. No checkpoint saved.")
                    sys.exit(1)
                grad_norm_sq = grad_norm_sq + p.grad.detach().norm() ** 2
        grad_norm = grad_norm_sq.sqrt()

        if not check_finite(f"Step {step}: gradient norm", grad_norm):
            print(f"\n  [FAIL] Step {step}: NaN/Inf in gradient norm. "
                  f"Stopping. No checkpoint saved.")
            sys.exit(1)

        # ---- Gradient clipping ----
        if tcfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)

        # ---- Optimizer step ----
        opt.step()

        # ---- Print step diagnostics ----
        dt = time.time() - t0
        print(f"  Step {step}/{args.steps}: loss={loss.item():.4f}, "
              f"grad_norm={grad_norm.item():.4f}, "
              f"time={dt:.2f}s")

        # ---- Save checkpoint (only if all finite) ----
        if step == args.steps:
            print(f"\n=== Saving checkpoint to {args.checkpoint} ===")
            torch.save({
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step,
                "finetune_step": step,
                "tokens_processed": step * tcfg.global_batch_size * tcfg.seq_len,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, args.checkpoint)
            print(f"  Checkpoint saved: {args.checkpoint}")

    print(f"\n=== Training completed successfully ===")
    print(f"  Steps: {args.steps}")
    print(f"  Checkpoint: {args.checkpoint}")
    sys.exit(0)


if __name__ == "__main__":
    main()
