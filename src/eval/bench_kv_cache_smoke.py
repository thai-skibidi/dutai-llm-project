#!/usr/bin/env python3
"""KV-cache CPU benchmark — SMOKE TEST (real 129M model, short sequence, RAM-safe).

Purpose: validate the full CPU pipeline (load 129M model in FP32, prefill + decode
with and without KV cache) and obtain timing + memory estimates before the full
benchmark. Uses a SHORT context (128) and FEW new tokens (8) to stay RAM/time safe.

NO GPU is used. Device is forced to CPU.
"""
import sys
import os
import time
import resource

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from src.config import load_config
from src.model.model import MiniLLM
from src.generate import InferenceEngine
from src.kv_cache import KVCache


def peak_rss_gb():
    # ru_maxrss is in KB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def main():
    ckpt_path = os.path.join(_ROOT, "checkpoints/dense_129m_lc4096_final.pt")
    print(f"=== KV-cache CPU SMOKE TEST ===")
    print(f"Checkpoint: {ckpt_path}")
    print(f"File size: {os.path.getsize(ckpt_path)/1e9:.3f} GB")
    print(f"Peak RSS before load: {peak_rss_gb():.2f} GB")

    # Load checkpoint (CPU)
    t0 = time.perf_counter()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"torch.load: {time.perf_counter()-t0:.1f}s, keys={list(ck.keys())}")
    print(f"Peak RSS after load: {peak_rss_gb():.2f} GB")

    # Build model on CPU in FP32
    if "model_cfg" in ck:
        mcfg = ck["model_cfg"]
    else:
        mcfg, _ = load_config("config/dense_129m_lc4096.yaml")
    print(f"Model: d_model={mcfg.d_model}, n_layers={mcfg.n_layers}, n_heads={mcfg.n_heads}, "
          f"n_kv_heads={mcfg.n_kv_heads}, head_dim={mcfg.head_dim}, max_context={mcfg.max_context}, "
          f"rope_ext_factor={mcfg.rope_ext_factor}")
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    model.float()  # FP32 for CPU
    model.eval()
    del ck
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"Model built. Peak RSS: {peak_rss_gb():.2f} GB")

    device = torch.device("cpu")
    engine = InferenceEngine(model, device, dtype=torch.float32)

    # Fixed prompt (128 tokens) from a deterministic source
    torch.manual_seed(42)
    L = 128
    prompt = torch.randint(10, 32000, (1, L))
    max_new = 8

    for use_cache in [True, False]:
        # Warmup (not timed)
        _ = engine.generate(prompt, max_new, temperature=None, use_cache=use_cache, eos_id=None)
        # Timed run
        t0 = time.perf_counter()
        out = engine.generate(prompt, max_new, temperature=None, use_cache=use_cache, eos_id=None)
        dt = time.perf_counter() - t0
        print(f"  use_cache={use_cache}: {max_new} new tokens in {dt:.2f}s "
              f"({max_new/dt:.1f} tok/s), peak RSS={peak_rss_gb():.2f} GB, "
              f"gen_ids={out[0, L:].tolist()}")

    print(f"\n=== SMOKE DONE. Peak RSS: {peak_rss_gb():.2f} GB ===")


if __name__ == "__main__":
    main()
