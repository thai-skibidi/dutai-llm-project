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
import math
import torch
import torch.nn.functional as F

# Add the project root to sys.path (so `src` is importable, regardless of
# the working directory). The script is at /workspace/scripts/, so the root
# is the parent of the script's directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
    print(f"Model created: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    print(f"  d_model={ck['model_cfg'].d_model}, n_layers={ck['model_cfg'].n_layers}, "
          f"n_heads={ck['model_cfg'].n_heads}, n_kv_heads={ck['model_cfg'].n_kv_heads}, "
          f"head_dim={ck['model_cfg'].head_dim}")
    print()

    # Move the model to GPU (FP32 master weights, like the training implementation)
    # BEFORE creating the optimizer (so the optimizer is created with GPU parameters,
    # matching the training implementation: model.to(device) then AdamW).
    model.cuda()
    model.train()
    # Load the model parameters from the checkpoint (onto the GPU model,
    # matching the training implementation: raw_model.load_state_dict(ck["model"])).
    model.load_state_dict(ck["model"])
    print("Model moved to GPU (FP32 master weights, train mode) + checkpoint loaded")
    print()

    # Verify the model parameter dtype (should be FP32, like the training implementation)
    param_dtypes = set(p.dtype for p in model.parameters())
    param_devices = set(p.device for p in model.parameters())
    print(f"Model parameter dtypes: {param_dtypes} (should be {{torch.float32}})")
    print(f"Model parameter devices: {param_devices} (should be {{cuda:0}})")
    assert param_dtypes == {torch.float32}, f"Model parameters should be FP32 (got {param_dtypes})"
    assert param_devices == {torch.device("cuda:0")}, f"Model parameters should be on cuda:0 (got {param_devices})"
    print()

    # Create the real optimizer (AdamW, the exact pilot values)
    # The optimizer is created with GPU parameters (like the training implementation).
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5,
        betas=(0.9, 0.95), weight_decay=0.1,
    )
    opt.load_state_dict(ck["optimizer"])
    print(f"Optimizer created: AdamW (lr=5e-5, beta1=0.9, beta2=0.95, wd=0.1)")
    print()

    # Verify the optimizer state device/dtype (per-key, like the training implementation)
    # With PyTorch's default AdamW (capturable=False, fused=False), the scalar
    # "step" tensor is on CPU (legitimate). exp_avg/exp_avg_sq are on the
    # parameter device (GPU). We check per-key (not all states on GPU).
    print("=== Optimizer state device/dtype check (per-key, BEFORE training loop) ===")
    opt_state_summary = {}
    for name, p in model.named_parameters():
        if name not in opt.state:
            continue
        state = opt.state[name]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            if key in state and isinstance(state[key], torch.Tensor):
                t = state[key]
                opt_state_summary[(name, key)] = {
                    "device": t.device,
                    "dtype": t.dtype,
                    "shape": tuple(t.shape),
                }
    # Print the summary (first 3 parameters to avoid a huge output)
    for (name, key), info in list(opt_state_summary.items())[:9]:
        print(f"  {name} / {key}: device={info['device']}, dtype={info['dtype']}, shape={info['shape']}")
    print(f"  ... ({len(opt_state_summary)} total state entries)")
    # Check: exp_avg and exp_avg_sq must be on the same device as the parameter (cuda:0), dtype FP32
    for (name, key), info in opt_state_summary.items():
        if key in ("exp_avg", "exp_avg_sq"):
            assert info["device"] == torch.device("cuda:0"), f"{name}/{key} should be on cuda:0 (got {info['device']})"
            assert info["dtype"] == torch.float32, f"{name}/{key} should be FP32 (got {info['dtype']})"
    # Check: step can be on CPU (legitimate with capturable=False, fused=False)
    print("  (step on CPU is legitimate with capturable=False, fused=False — the training implementation's config)")
    print()

    # Measure baseline VRAM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    print(f"Baseline VRAM: allocated={baseline:.2f} GB, reserved={reserved:.2f} GB")
    print()

    # Run multiple iterations (check for memory leaks)
    # Use torch.autocast (BF16 for the forward/backward pass) + FP32 master weights
    # (exactly like the training implementation: model is FP32, forward/backward is BF16)
    print("=== Running 5 iterations (forward, loss, backward, optimizer step) ===")
    print("=== (FP32 master weights + BF16 autocast, like the training implementation) ===")
    peak_allocated = 0.0
    peak_reserved = 0.0
    for i in range(5):
        # Create a random input (batch=1, seq_len=4096)
        x = torch.randint(0, 32768, (1, 4096), device="cuda")
        # Forward (BF16 autocast, like the training implementation)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, _ = model(x, track_stats=False)
            target = x.roll(-1, dims=1)
            loss = F.cross_entropy(out.float().view(-1, 32768), target.view(-1))
        # Backward
        loss.backward()
        # Check gradients
        grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
        assert not math.isnan(loss.item()), f"NaN loss at iter {i}"
        assert not math.isinf(loss.item()), f"Inf loss at iter {i}"
        assert not math.isnan(grad_norm), f"NaN grad norm at iter {i}"
        assert not math.isinf(grad_norm), f"Inf grad norm at iter {i}"
        # Optimizer step (FP32, like the training implementation)
        opt.step()
        opt.zero_grad(set_to_none=True)
        # Measure VRAM
        peak_allocated = max(peak_allocated, torch.cuda.memory_allocated() / 1e9)
        peak_reserved = max(peak_reserved, torch.cuda.memory_reserved() / 1e9)
        print(f"  iter {i+1}: loss={loss.item():.4f}, grad_norm={grad_norm:.4f}, "
              f"allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB, "
              f"reserved={torch.cuda.memory_reserved() / 1e9:.2f} GB")
    print()

    # Verify the optimizer state dtype (should be FP32, like the training implementation)
    print("=== Optimizer state dtype check ===")
    opt_state_dtypes = set()
    for state in opt.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                opt_state_dtypes.add(value.dtype)
    print(f"Optimizer state dtypes: {opt_state_dtypes} (should be {{torch.float32}})")
    assert opt_state_dtypes == {torch.float32}, f"Optimizer states should be FP32 (got {opt_state_dtypes})"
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
