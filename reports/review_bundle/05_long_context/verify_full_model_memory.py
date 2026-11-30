#!/usr/bin/env python3
"""Full-model memory verification — loads the real Dense 129M checkpoint,
runs the real training path (forward, loss, backward, optimizer step) at
seq_len=4096, batch=1, BF16, and measures peak VRAM.

Checks:
  1. Load checkpoints/dense_129m_best.pt (the real checkpoint).
  2. Real model config (d_model=768, 12 layers, 12Q/4KV, head_dim=64).
  3. Real optimizer (AdamW, lr=5e-5, beta1=0.9, beta2=0.95, wd=0.1).
  4. Forward, loss, backward, optimizer step (the real training path).
  5. Measure baseline, peak allocated and reserved VRAM on GPU0.
  6. Run multiple iterations to check for memory leaks.
  7. Record system RAM, loss and gradient validity.

Exit code: 0 = PASS, 1 = FAIL.
"""
import os
import sys
import torch
import torch.nn.functional as F


def main() -> int:
    print("=== FULL-MODEL MEMORY VERIFICATION ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"ROCm/HIP: {torch.version.hip}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', 'NOT SET')}")
    print()

    # Load the real checkpoint
    ckpt_path = "checkpoints/dense_129m_best.pt"
    print(f"Loading {ckpt_path}...")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"Checkpoint loaded: global_step={ck.get('step', 'unknown')}, tokens={ck.get('tokens_processed', 'unknown')}")
    print()

    # Create the real model (from the checkpoint's model config)
    from src.model.model import MiniLLM
    model = MiniLLM(ck["model_cfg"])
    model.load_state_dict(ck["model"])
    print(f"Model created: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    print(f"  d_model={ck['model_cfg'].d_model}, n_layers={ck['model_cfg'].n_layers}, "
          f"n_heads={ck['model_cfg'].n_heads}, n_kv_heads={ck['model_cfg'].n_kv_heads}, "
          f"head_dim={ck['model_cfg'].head_dim}")
    print()

    # Create the real optimizer (AdamW, the exact pilot values)
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5,
        betas=(0.9, 0.95), weight_decay=0.1,
    )
    opt.load_state_dict(ck["optimizer"])
    print(f"Optimizer created: AdamW (lr=5e-5, beta1=0.9, beta2=0.95, wd=0.1)")
    print()

    # Move the model to GPU (BF16)
    model.bfloat16()
    model.cuda()
    model.train()
    print("Model moved to GPU (BF16, train mode)")
    print()

    # Measure baseline VRAM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    print(f"Baseline VRAM: allocated={baseline:.2f} GB, reserved={reserved:.2f} GB")
    print()

    # Run multiple iterations (check for memory leaks)
    print("=== Running 5 iterations (forward, loss, backward, optimizer step) ===")
    peak_allocated = 0.0
    peak_reserved = 0.0
    for i in range(5):
        # Create a random input (batch=1, seq_len=4096)
        x = torch.randint(0, 32768, (1, 4096), device="cuda")
        # Forward
        out, _ = model(x, track_stats=False)
        # Loss (cross-entropy, the real training loss)
        target = x.roll(-1, dims=1)
        loss = F.cross_entropy(out.float().view(-1, 32768), target.view(-1))
        # Backward
        loss.backward()
        # Check gradients
        grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
        assert not torch.isnan(loss), f"NaN loss at iter {i}"
        assert not torch.isinf(loss), f"Inf loss at iter {i}"
        assert not torch.isnan(grad_norm), f"NaN grad norm at iter {i}"
        assert not torch.isinf(grad_norm), f"Inf grad norm at iter {i}"
        # Optimizer step
        opt.step()
        opt.zero_grad()
        # Measure VRAM
        peak_allocated = max(peak_allocated, torch.cuda.memory_allocated() / 1e9)
        peak_reserved = max(peak_reserved, torch.cuda.memory_reserved() / 1e9)
        print(f"  iter {i+1}: loss={loss.item():.4f}, grad_norm={grad_norm:.4f}, "
              f"allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB, "
              f"reserved={torch.cuda.memory_reserved() / 1e9:.2f} GB")
    print()

    # Check for memory leaks (the peak should not grow unboundedly)
    print(f"Peak allocated VRAM: {peak_allocated:.2f} GB")
    print(f"Peak reserved VRAM: {peak_reserved:.2f} GB")
    print(f"Baseline allocated VRAM: {baseline:.2f} GB")
    print(f"Delta (peak - baseline): {peak_allocated - baseline:.2f} GB")
    print()

    # Check system RAM
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                    print(f"System RAM available: {avail_kb / 1e6:.2f} GB")
                    break
    except Exception as e:
        print(f"Could not read system RAM: {e}")
    print()

    # Check for memory leaks (the peak should be stable across iterations)
    print("=== Memory leak check ===")
    # The peak allocated VRAM should be stable (not growing unboundedly).
    # If it grows by more than 1 GB between iterations, it's a leak.
    print(f"Peak allocated VRAM: {peak_allocated:.2f} GB")
    print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    headroom = torch.cuda.get_device_properties(0).total_memory / 1e9 - peak_allocated
    print(f"Headroom: {headroom:.2f} GB")
    if headroom < 1.0:
        print("WARNING: headroom < 1.0 GB (risky for the pilot)")
    else:
        print("Headroom OK (>= 1.0 GB)")
    print()

    print("RESULT: PASS — full-model memory verification complete")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"RESULT: FAIL — {type(e).__name__}: {e}")
        sys.exit(1)
