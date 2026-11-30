#!/usr/bin/env python3
"""SDPA backend verification — confirms the EFFICIENT backend actually runs
on ROCm/gfx1200 (no MATH fallback), with the pilot's exact shapes.

Checks:
  1. PyTorch/ROCm version, GPU architecture.
  2. EFFICIENT_ATTENTION forced via sdpa_kernel (no fallback to MATH).
  3. BF16, B=1, Q heads=12, KV heads=4, seq=4096, head_dim=64.
  4. Forward + backward, finite output and gradients.
  5. GQA expansion (expand_to) — verify the mapping and memory cost.
  6. Report the exact backend, exception, and result.

Exit code: 0 = PASS, 1 = FAIL.
"""
import sys
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def main() -> int:
    print("=== SDPA BACKEND VERIFICATION ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"ROCm/HIP: {torch.version.hip}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Capability: {torch.cuda.get_device_capability(0)}")
    print(f"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={__import__('os').environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', 'NOT SET')}")
    print()

    # Pilot config: B=1, Q heads=12, KV heads=4, seq=4096, head_dim=64
    B, HQ, HK, S, HD = 1, 12, 4, 4096, 64
    n_rep = HQ // HK
    print(f"Config: B={B}, Q heads={HQ}, KV heads={HK}, seq={S}, head_dim={HD}, n_rep={n_rep}")
    print()

    # Create BF16 tensors with the pilot's exact shapes
    torch.manual_seed(0)
    q = torch.randn(B, HQ, S, HD, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, HK, S, HD, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, HK, S, HD, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # GQA expansion (the exact code from attention.py)
    ke = k.unsqueeze(2).expand(B, HK, n_rep, S, HD).reshape(B, HQ, S, HD)
    ve = v.unsqueeze(2).expand(B, HK, n_rep, S, HD).reshape(B, HQ, S, HD)
    print(f"Original K: shape={list(k.shape)}, nbytes={k.element_size() * k.nelement() / 1e6:.2f} MB")
    print(f"Expanded K: shape={list(ke.shape)}, nbytes={ke.element_size() * ke.nelement() / 1e6:.2f} MB")
    print(f"Memory delta (K+V): {2 * (ke.element_size() * ke.nelement() - k.element_size() * k.nelement()) / 1e6:.2f} MB")
    print()

    # Verify the GQA mapping (query head h uses KV head h // n_rep)
    mapping_ok = True
    for q_head in range(HQ):
        kv_head = q_head // n_rep
        if not torch.equal(ke[0, q_head], k[0, kv_head]):
            mapping_ok = False
            print(f"  MAPPING FAIL: query head {q_head} != KV head {kv_head}")
    print(f"GQA mapping: {'PASS' if mapping_ok else 'FAIL'}")
    print()

    # Force the EFFICIENT backend (no fallback to MATH)
    print("=== Forcing EFFICIENT_ATTENTION (no MATH fallback) ===")
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = F.scaled_dot_product_attention(q, ke, ve, is_causal=True)
        print(f"Forward: OK, out shape={list(out.shape)}, dtype={out.dtype}")
        assert not torch.isnan(out).any(), "NaN in output"
        assert not torch.isinf(out).any(), "Inf in output"
        print("Output: finite (no NaN/Inf)")

        # Backward
        out.sum().backward()
        print("Backward: OK")
        for name, t in [("q", q), ("k", k), ("v", v)]:
            assert t.grad is not None, f"{name}.grad is None"
            assert not torch.isnan(t.grad).any(), f"NaN in {name}.grad"
            assert not torch.isinf(t.grad).any(), f"Inf in {name}.grad"
        print("Gradients: finite (no NaN/Inf)")
        print()
        print("RESULT: PASS — EFFICIENT_ATTENTION ran (no MATH fallback)")
        return 0
    except Exception as e:
        print(f"RESULT: FAIL — {type(e).__name__}: {e}")
        print()
        print("Diagnosis: if this is 'No available kernel', the EFFICIENT backend is")
        print("unavailable on this GPU. Check TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
