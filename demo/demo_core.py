"""DUT AI LLM capstone demo — shared core.

Reuses the project's ACTUAL components (no second model implementation):
  - src/model/model.py::MiniLLM
  - src/config.py::load_config
  - src/generate.py::InferenceEngine (KV cache ON/OFF, greedy/temp/top-k/top-p, EOS)
  - src/kv_cache.py::KVCache (via InferenceEngine)
  - src/quant/quantize.py (INT8 load / dequantize / size measurement)
  - data/tokenizer/tokenizer.json (self-trained byte-level BPE, 32,768)

All metrics are measured LIVE at run time (wall clock + torch.cuda memory API).
Nothing is hardcoded from historical benchmarks; recorded evidence is always
labeled "recorded" with its source file.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402

from src.config import load_config  # noqa: E402
from src.generate import InferenceEngine  # noqa: E402
from src.model.model import MiniLLM  # noqa: E402
from src.quant.quantize import load_quantized, measure_size  # noqa: E402

DEFAULT_TOKENIZER = os.path.join(_ROOT, "data", "tokenizer", "tokenizer.json")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Recorded INT8 evidence (2026-11-28 GPU run, dequantized inference) — cited only
# as recorded evidence, never as live results.
INT8_EVIDENCE = {
    "file": "experiment_results/int8/result.csv",
    "date": "2026-11-28",
    "rows": {
        "dense_129m_bf16": {"ppl": 5.1770, "throughput_tok_s": 758, "vram_peak_gb": 0.43},
        "dense_129m_int8": {"ppl": 5.1767, "throughput_tok_s": 82777, "vram_peak_gb": 0.43},
        "moe4_int8": {"ppl": 5.3078, "throughput_tok_s": 1425, "vram_peak_gb": 0.40},
    },
    "output_error_bf16_vs_int8": 0.062051,
}

MODELS = {
    "dense": {
        "label": "Dense 129M",
        "ckpt": os.path.join(_ROOT, "checkpoints", "dense_129m_best.pt"),
        "config": os.path.join(_ROOT, "config", "dense_129m.yaml"),
    },
    "moe4": {
        "label": "MoE-4 (Top-2, 4 experts/layer)",
        "ckpt": os.path.join(_ROOT, "checkpoints", "moe4_best.pt"),
        "config": os.path.join(_ROOT, "config", "moe4.yaml"),
    },
    "lc4096": {
        "label": "Dense 129M LC4096 (RoPE x2, 4096 context)",
        "ckpt": os.path.join(_ROOT, "checkpoints", "dense_129m_lc4096_final.pt"),
        "config": os.path.join(_ROOT, "config", "dense_129m_lc4096.yaml"),
    },
    "dense_int8": {
        "label": "Dense 129M INT8 (dequantized — storage-only)",
        "ckpt": os.path.join(_ROOT, "checkpoints", "dense_129m_best_int8.pt"),
        "config": os.path.join(_ROOT, "config", "dense_129m.yaml"),
    },
}


def load_tokenizer(path: str = DEFAULT_TOKENIZER):
    from tokenizers import Tokenizer
    if not os.path.isfile(path):
        raise SystemExit(f"ERROR: tokenizer not found: {path}")
    return Tokenizer.from_file(path)


def load_model(ckpt: str, device: torch.device, label: str):
    """Load a project checkpoint into the real MiniLLM (strict state_dict)."""
    if not os.path.isfile(ckpt):
        raise SystemExit(
            f"ERROR: checkpoint not found: {ckpt}\n"
            f"Place the {label} checkpoint at that path (see demo/README.md). "
            f"The demo will NOT silently load a different model.")
    t0 = time.perf_counter()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    for key in ("model", "model_cfg"):
        if key not in ck:
            raise SystemExit(f"ERROR: checkpoint {ckpt} missing key '{key}' (not a project checkpoint?)")
    mcfg = ck["model_cfg"]
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])  # strict=True: raises on missing keys / shape mismatch
    _cast(model, device)
    model.eval()
    n_total, n_active = mcfg.count_params()
    meta = {
        "step": ck.get("step"),
        "tokens_processed": ck.get("tokens_processed"),
        "load_s": time.perf_counter() - t0,
        "n_total": n_total,
        "n_active": n_active,
    }
    del ck
    return model, mcfg, meta


def load_quantized_model(int8_ckpt: str, config_path: str, device: torch.device, label: str):
    """Load an INT8 checkpoint, dequantize to float, build the real MiniLLM.

    This is the project's storage-only path: int8 file -> dequantize ->
    normal bf16/fp32 inference. NO int8 compute (no INT8 GEMM kernel on
    gfx1200 / ROCm 10.2).
    """
    if not os.path.isfile(int8_ckpt):
        raise SystemExit(f"ERROR: INT8 checkpoint not found: {int8_ckpt}")
    t0 = time.perf_counter()
    quant, scales, passthrough, metadata = load_quantized(int8_ckpt)
    sd = {}
    for name in quant:
        sd[name] = quant[name].float() * scales[name].unsqueeze(1)  # dequantize (fp32)
    for name, t in passthrough.items():
        sd[name] = t
    mcfg, _ = load_config(config_path)
    model = MiniLLM(mcfg)
    model.load_state_dict(sd)
    _cast(model, device)
    model.eval()
    n_total, n_active = mcfg.count_params()
    meta = {
        "load_s": time.perf_counter() - t0,
        "n_total": n_total,
        "n_active": n_active,
        "int8_metadata": metadata,
    }
    del quant, scales, passthrough, sd
    return model, mcfg, meta


def _cast(model, device: torch.device) -> None:
    if device.type == "cuda":
        model.bfloat16()
    else:
        model.float()
    model.to(device)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("ERROR: --device cuda requested but no CUDA device is available.")
    return torch.device(choice)


class ModelSession:
    """One loaded model + engine, kept in memory across prompts."""

    def __init__(self, key: str, device: torch.device, quantized: bool = False):
        spec = MODELS[key]
        if quantized:
            self.model, self.mcfg, self.meta = load_quantized_model(
                spec["ckpt"], spec["config"], device, spec["label"])
        else:
            self.model, self.mcfg, self.meta = load_model(spec["ckpt"], device, spec["label"])
        self.key = key
        self.label = spec["label"]
        self.device = device
        self.engine = InferenceEngine(self.model, device)

    def describe(self) -> None:
        mcfg, meta = self.mcfg, self.meta
        arch = f"{mcfg.n_layers} layers, d_model {mcfg.d_model}, GQA {mcfg.n_heads}Q/{mcfg.n_kv_heads}KV"
        if mcfg.is_moe:
            arch += f", MoE {mcfg.n_experts} experts/layer Top-{mcfg.top_k} (active {meta['n_active']:,}/token)"
        if mcfg.rope_ext_factor > 1.0:
            arch += f", RoPE x{mcfg.rope_ext_factor:g} (max_context {mcfg.max_context})"
        print(f"  {self.label:42s} READY")
        print(f"      arch: {arch}")
        print(f"      params: {meta['n_total']:,} total"
              + (f" / {meta['n_active']:,} active per token" if mcfg.is_moe else ""))
        extra = ""
        if meta.get("step") is not None:
            extra = f" | step {meta['step']:,}"
            if meta.get("tokens_processed"):
                extra += f" ({meta['tokens_processed']:,} tokens)"
        print(f"      device: {self.device} | dtype: {'bf16' if self.device.type == 'cuda' else 'fp32'}"
              f"{extra} | load {meta['load_s']:.1f}s")

    def release(self) -> None:
        """Free this model (weights + engine) so the next mode starts clean."""
        del self.engine
        del self.model
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def vram_baseline(device: torch.device) -> int | None:
    """Reset peak stats and return the current allocation (baseline) for one timed
    region; None on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device)


def vram_peak_delta(device: torch.device, baseline: int) -> int:
    return torch.cuda.max_memory_allocated(device) - baseline


def timed_generate(session: ModelSession, prompt_ids: torch.Tensor, gen: dict,
                  eos_id: int | None, use_cache: bool = True, do_ttft: bool = True) -> dict:
    """One measured generation using the project's InferenceEngine.

    do_ttft: run a 1-token generation first (prefill + first decode step) to
    measure time-to-first-token; the full run then gives total/decode times.
    Both runs re-seed when gen['seed'] is set, so outputs are reproducible.
    """
    out = {"n_new": 0, "ttft_s": None, "total_s": None, "decode_s": None,
          "throughput_tps": None, "decode_tps": None,
          "peak_delta_mb": None, "baseline_mb": None, "ids": None}
    if gen.get("seed") is not None:
        torch.manual_seed(gen["seed"])
    if do_ttft:
        t0 = time.perf_counter()
        engine_generate(session, prompt_ids, 1, gen, eos_id, use_cache)
        sync(session.device)
        out["ttft_s"] = time.perf_counter() - t0

    vram = vram_baseline(session.device)
    t0 = time.perf_counter()
    full = engine_generate(session, prompt_ids, gen["max_new"], gen, eos_id, use_cache)
    sync(session.device)
    out["total_s"] = time.perf_counter() - t0
    n_new = full.shape[1] - prompt_ids.shape[1]
    out["n_new"] = n_new
    out["ids"] = full[0, prompt_ids.shape[1]:]
    if n_new > 0:
        out["throughput_tps"] = n_new / out["total_s"] if out["total_s"] > 0 else None
    if out["ttft_s"] is not None and n_new > 1:
        out["decode_s"] = max(out["total_s"] - out["ttft_s"], 1e-9)
        out["decode_tps"] = (n_new - 1) / out["decode_s"]
    if vram is not None:
        out["baseline_mb"] = vram / 1e6
        out["peak_delta_mb"] = vram_peak_delta(session.device, vram) / 1e6
    return out


def engine_generate(session: ModelSession, prompt_ids: torch.Tensor, max_new: int,
                   gen: dict, eos_id: int | None, use_cache: bool) -> torch.Tensor:
    return session.engine.generate(
        prompt_ids, max_new,
        temperature=gen.get("temperature"), top_k=gen.get("top_k"), top_p=gen.get("top_p"),
        use_cache=use_cache, eos_id=eos_id)


def warmup(session: ModelSession, gen: dict, eos_id: int | None) -> None:
    """One untimed short generation (kernel JIT, allocator) before timing."""
    ids = torch.tensor([[2]], device=session.device)  # <bos>
    engine_generate(session, ids, 4, gen, eos_id, use_cache=True)
    sync(session.device)


def check_context(prompt_ids: torch.Tensor, mcfg, max_new: int) -> None:
    """Warn (never truncate) when prompt + max_new exceeds the trained context."""
    if prompt_ids.shape[1] + max_new > mcfg.max_context:
        print(f"  [warn] prompt ({prompt_ids.shape[1]} tok) + max_new ({max_new}) exceeds "
              f"the model's trained context ({mcfg.max_context}). The prompt is NOT "
              f"truncated; quality may degrade.")


def decode_display(ids: torch.Tensor, tok, eos_id: int | None) -> str:
    """Decode for display, dropping the EOS token if the engine returned it."""
    if eos_id is not None:
        ids = ids[ids != eos_id]
    return tok.decode(ids.tolist())


def kv_cache_bytes(mcfg, prompt_len: int, max_new: int, dtype: torch.dtype) -> int:
    """Exact pre-allocated KV cache size (K+V, all layers) for one generation."""
    return 2 * mcfg.n_layers * mcfg.n_kv_heads * (prompt_len + max_new) * mcfg.head_dim * torch.tensor(0, dtype=dtype).element_size()


def build_context_ids(tok, target_len: int, passage: str) -> list[int]:
    """Build a synthetic context of EXACTLY target_len tokens from a passage
    (repeated until long enough, then trimmed). Clearly synthetic padding."""
    base = tok.encode(passage, add_special_tokens=False).ids
    if not base:
        raise SystemExit("ERROR: empty passage for context building")
    ids: list[int] = []
    while len(ids) < target_len:
        ids.extend(base)
    return ids[:target_len]


def needle_probe(tok, context_ids: list[int], needle: str, question: str,
                position: str) -> dict:
    """Simple recall probe: place `needle` at head/middle/tail of the context,
    ask `question`, check whether the needle keyword appears in the output.
    This is a simple probe, NOT the project's NIAH benchmark."""
    n = len(context_ids)
    q_ids = tok.encode(question, add_special_tokens=False).ids
    needle_ids = tok.encode(needle, add_special_tokens=False).ids
    if position == "head":
        ctx = needle_ids + context_ids[: max(0, n - len(needle_ids))]
    elif position == "middle":
        half = n // 2
        ctx = context_ids[:half] + needle_ids + context_ids[half:]
        ctx = ctx[:n]  # trim so the context length stays n
    else:  # tail
        ctx = context_ids[: max(0, n - len(needle_ids))] + needle_ids
    ctx = ctx[:n]
    full = ctx + q_ids
    return {"position": position, "context_len": len(ctx), "question": question,
            "needle": needle, "full_ids": full}


def save_result(mode: str, record: dict, results_dir: str = RESULTS_DIR) -> str:
    """Save one record: JSON file (per prompt) + append a CSV row. Never touches
    experiment_results/ (historical benchmarks)."""
    os.makedirs(results_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    jpath = os.path.join(results_dir, f"{mode}_{ts}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, default=str)
    cpath = os.path.join(results_dir, f"{mode}.csv")
    new = not os.path.exists(cpath)
    with open(cpath, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "mode", "model", "prompt_tokens", "n_new",
                       "ttft_s", "total_s", "decode_s", "throughput_tps", "decode_tps",
                       "peak_delta_mb", "prompt", "output"])
        r = record.get("row", record)
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), mode, r.get("model", ""),
                    r.get("prompt_tokens", ""), r.get("n_new", ""),
                    _f(r.get("ttft_s")), _f(r.get("total_s")), _f(r.get("decode_s")),
                    _f(r.get("throughput_tps")), _f(r.get("decode_tps")),
                    _f(r.get("peak_delta_mb")),
                    str(r.get("prompt", ""))[:80], str(r.get("output", ""))[:200]])
    return jpath


def _f(v) -> str:
    if v is None:
        return ""
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)
