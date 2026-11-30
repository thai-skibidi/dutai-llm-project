#!/usr/bin/env python3
"""SFT smoke test — verify labels, loss masking, and gradients before the real training.

Checks:
  1. The labels are correct (prompt tokens are -100, padding tokens are -100,
     response tokens are not -100).
  2. The loss is finite.
  3. The gradients are finite.
  4. The first response token is included in the loss.
  5. The EOS in the response is included in the loss.

Uses CPU (no GPU). Exit code: 0 = PASS, 1 = FAIL.
"""
import os
import sys

import torch

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config
from src.data.sft_dataset import SFTDataset
from src.model.model import MiniLLM


def main() -> None:
    print("=== SFT Smoke Test ===")

    # ---- 1. Load the config and dataset ----
    mcfg, tcfg = load_config("config/dense_129m_lc4096_sft.yaml")
    print(f"  Config: sft={tcfg.sft}, seq_len={tcfg.seq_len}, batch_size={tcfg.batch_size}")

    ds = SFTDataset(tcfg.train_bin, tcfg.sft_meta, tcfg.seq_len)
    print(f"  Dataset: {len(ds)} samples")

    # ---- 2. Load the model (CPU, FP32) ----
    ck = torch.load("checkpoints/dense_129m_lc4096_final.pt", map_location="cpu", weights_only=False)
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    model.train()
    print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params (CPU, FP32)")

    # ---- 3. Check the labels (a few samples) ----
    print("\n=== Checking labels ===")
    all_pass = True
    for idx in [0, 50, 100, 149]:
        input_ids, targets, prompt_length, valid_length = ds[idx]
        labels = ds.make_labels(targets, prompt_length, valid_length)
        n_masked = (labels == -100).sum().item()
        n_unmasked = (labels != -100).sum().item()

        # Check: the first response token is included in the loss
        first_response_idx = prompt_length - 1
        first_response_ok = labels[first_response_idx].item() != -100

        # Check: the EOS is included in the loss
        eos_idx = valid_length - 2
        eos_ok = labels[eos_idx].item() != -100

        # Check: the padding is masked
        if valid_length - 1 < len(labels):
            pad_idx = valid_length - 1
            pad_ok = labels[pad_idx].item() == -100
        else:
            pad_ok = True  # no padding

        # Check: the prompt tokens are masked (except the last one)
        if prompt_length - 1 > 0:
            prompt_masked = all(labels[i].item() == -100 for i in range(prompt_length - 1))
        else:
            prompt_masked = True

        sample_pass = first_response_ok and eos_ok and pad_ok and prompt_masked
        all_pass = all_pass and sample_pass
        print(f"  Sample {idx}: prompt_length={prompt_length}, valid_length={valid_length}, "
              f"masked={n_masked}, unmasked={n_unmasked}, "
              f"first_response_ok={first_response_ok}, eos_ok={eos_ok}, "
              f"pad_ok={pad_ok}, prompt_masked={prompt_masked}, "
              f"PASS={sample_pass}")

    # ---- 4. Check the loss and gradients (one sample, GPU only) ----
    print("\n=== Checking loss and gradients (GPU only) ===")
    if not torch.cuda.is_available():
        print("  GPU not available — CANNOT verify loss and gradients")
        print("  RESULT: FAIL — GPU checks not performed (exit 2)")
        sys.exit(2)
    else:
        # Check if the GPU has enough VRAM (need >= 4 GB free)
        vram_free = torch.cuda.mem_get_info()[0] / 1e9
        if vram_free < 4.0:
            print(f"  GPU has insufficient VRAM ({vram_free:.2f} GB < 4.0 GB)")
            print(f"  (the GPU is likely in use by another process; free the GPU before running)")
            print("  RESULT: FAIL — GPU checks not performed (exit 2)")
            sys.exit(2)
        else:
            device = torch.device("cuda:0")
            model.to(device)
            input_ids, targets, prompt_length, valid_length = ds[0]
            labels = ds.make_labels(targets, prompt_length, valid_length)
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            # Forward pass
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(input_ids.unsqueeze(0))
                ce = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, mcfg.vocab_size), labels.reshape(-1), ignore_index=-100
                )
            loss = ce  # no aux loss for the smoke test

            # Check: the loss is finite
            loss_finite = torch.isfinite(loss)
            print(f"  Loss: {loss.item():.4f} (finite: {loss_finite})")

            # Backward pass
            loss.backward()

            # Check: the gradients are finite
            grad_norm_sq = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None)
            grad_norm = grad_norm_sq ** 0.5
            grad_finite = torch.isfinite(torch.tensor(grad_norm))
            print(f"  Gradient norm: {grad_norm:.4f} (finite: {grad_finite})")

            # Check: the optimizer step can be executed
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            opt.step()
            opt_step_ok = True
            print(f"  Optimizer step: executed successfully")

    # ---- 5. Final verdict ----
    print("\n=== Verdict ===")
    if all_pass and loss_finite and grad_finite and opt_step_ok:
        print("  RESULT: PASS — all checks passed")
        sys.exit(0)
    else:
        print("  RESULT: FAIL — some checks failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
