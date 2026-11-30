"""Needle In A Haystack (NIAH) — self-built retrieval benchmark.

For each (context_length, depth) pair:
  1. Build a haystack of plain text (from the corpus, seeded) up to context_length tokens.
  2. Insert a needle sentence at the target depth (10%..90%).
  3. Prompt: "What is the secret code? Answer with the code only."
  4. Generate (greedy, with KV cache) and check exact match of the code.

Status per case (DISTINCT — benchmark bug vs model capability):
  - "invalid": needle or prompt truncated by the context budget (benchmark issue,
    NOT a model answer). Excluded from accuracy.
  - "wrong":   model saw the full needle+prompt but did not return the code
               (capability limit of the base model).
  - "correct": model returned the code.

RoPE extension (for long-context inference beyond the trained 2048):
  - --rope-ext-factor F (default 1.0 = original behavior, no extension).
  - --rope-interpolation: use Linear Position Interpolation (positions / F)
    instead of Base-Frequency Scaling (theta * F). The two methods use the
    SAME factor value but with DIFFERENT semantics (see test_rope_long_context).

Criteria (UNCHANGED — not adjusted to make results look better): needle
format, prompt, exact-match of the code.

Records: needle, haystack length, needle position, context length, seed,
status, generated text. Aggregates accuracy by context length and by depth.

Usage:
  python3 src/eval/niah.py --ckpt checkpoints/dense_final.pt \
      --tokenizer data/tokenizer/tokenizer.json \
      --haystack data/corpus/train.txt \
      --lengths 512 1024 2048 4096 8192 --depths 0.1 0.25 0.5 0.75 0.9 \
      --rope-ext-factor 2.0 \
      --out logs/niah_dense.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
from tokenizers import Tokenizer

# Bootstrap: works both as `python3 src/eval/niah.py` and `python3 -m src.eval.niah`
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.generate import InferenceEngine
from src.model.model import MiniLLM


def build_haystack_ids(tok: Tokenizer, text: str, target_len: int, rng: random.Random) -> list[int]:
    """Build up to `target_len` haystack tokens from a random window of the
    ACTUAL corpus. NO repetition: a short corpus yields FEWER tokens than
    target_len (the caller checks haystack_sufficient and marks the case
    invalid). We do NOT repeat the corpus to fabricate length.

    The character->token ratio for byte-level BPE is ~2.5-4, so a fixed
    character multiple is NOT a reliable proxy for a token count. We start with
    a 4x character window (bounded by the corpus length) and expand (doubling,
    bounded by the corpus length) until tokenization yields at least
    `target_len` tokens. If the corpus has fewer tokens than target_len, we
    return the actual (fewer) tokens.
    """
    n = len(text)
    if n == 0:
        return []
    window_chars = min(target_len * 4, n)
    ids: list[int] = []
    for _ in range(6):
        start = rng.randint(0, max(0, n - window_chars))
        window = text[start : start + window_chars]
        ids = tok.encode(window, add_special_tokens=False).ids
        if len(ids) >= target_len:
            return ids[:target_len]
        # Expand the window (bounded by the corpus length; NO repeat).
        new_window = min(window_chars * 2, n)
        if new_window == window_chars:
            break  # already at the whole corpus
        window_chars = new_window
    # Return what we have (may be < target_len if the corpus is too small).
    return ids[:target_len]


def apply_rope_extension(model: MiniLLM, ext_factor: float, use_interpolation: bool) -> None:
    """Apply a RoPE context extension to every block's RoPE module.

    - Base-Frequency Scaling (use_interpolation=False): theta' = theta * ext_factor.
      inv_freq is recomputed from theta'. Position p then has the same angle as
      p/ext_factor under the original theta.
    - Linear Position Interpolation (use_interpolation=True): positions are divided
      by ext_factor at forward time; inv_freq stays at the base theta.

    ext_factor=1.0 with use_interpolation=False reproduces the ORIGINAL behavior
    (inv_freq from base theta, no position scaling) — verified by test.
    """
    base_theta = model.cfg.rope_theta
    for block in model.blocks:
        rope = block.attn.rope
        half = rope.head_dim // 2
        if use_interpolation:
            # PI: inv_freq from BASE theta; positions / ext_factor at forward.
            rope.use_interpolation = True
            rope.ext_factor = ext_factor
            rope.theta = base_theta
        else:
            # Base-frequency scaling: inv_freq from theta * ext_factor.
            rope.use_interpolation = False
            rope.ext_factor = ext_factor
            rope.theta = base_theta * ext_factor
        inv_freq = 1.0 / (
            rope.theta ** (torch.arange(0, half, dtype=torch.float32) / half)
        )
        rope.inv_freq = inv_freq.to(rope.inv_freq.device, rope.inv_freq.dtype)


def build_niah_input(tok: Tokenizer, corpus: str, L: int, depth: float,
                     seed: int) -> dict:
    """Build the (haystack + needle + prompt) input for one NIAH case.

    The needle is inserted at the TARGET DEPTH: the needle's start position is
    `depth * L` (a fraction of the total context length L). Layout:
        [haystack_before] [needle] [haystack_after] [prompt]
    The prompt is always LAST. The total is exactly L tokens (no truncation)
    when the needle fits at the target depth.

    actual_depth = (needle start position) / L  — measured over the FULL context
    (haystack + needle + prompt), i.e. the fraction of the context before the
    needle. This is the standard NIAH depth definition.

    Returns the token sequence, the component ids, and truncation flags.
    Separated from generation so tests can verify input construction without a model.
    """
    rng = random.Random(seed + L * 100 + int(depth * 100))
    code = f"CODE-{rng.randint(100000, 999999)}"
    needle = f"The secret code is {code}. Remember it."
    needle_ids = tok.encode(needle, add_special_tokens=False).ids
    prompt = "What is the secret code? Answer with the code only."
    prompt_ids = tok.encode(prompt, add_special_tokens=False).ids

    overhead = len(needle_ids) + len(prompt_ids)
    # Target: the needle starts at position depth * L (fraction of total context).
    hay_before_len = int(round(depth * L))
    # Haystack after the needle = remaining haystack budget.
    hay_after_len = (L - overhead) - hay_before_len

    # If the needle cannot be placed at the target depth without going negative
    # (haystack_after < 0) or before position 0, the case is INVALID (the needle
    # would be truncated / the prompt would be cut). Mark it and return a
    # best-effort sequence for inspection.
    fits = (hay_before_len >= 0) and (hay_after_len >= 0)

    # Build the full haystack (before + after) and split it at the target depth.
    hay_total = max(64, hay_before_len + hay_after_len) if fits else max(64, L - overhead)
    hay_ids = build_haystack_ids(tok, corpus, hay_total, rng)
    # Check the ACTUAL haystack length: build_haystack_ids may return FEWER
    # tokens than requested if the corpus is too small. If it cannot fill the
    # haystack budget, the context budget is not met -> the case is INVALID
    # (insufficient corpus), NOT scored. Do NOT proceed with fits=True.
    haystack_sufficient = (
        len(hay_ids) >= (hay_before_len + hay_after_len) if fits else False
    )
    if fits and not haystack_sufficient:
        fits = False  # cannot fill the budget at the target depth -> invalid
    if fits:
        hay_before = hay_ids[:hay_before_len]
        hay_after = hay_ids[hay_before_len : hay_before_len + hay_after_len]
        seq = (hay_before + needle_ids + hay_after + prompt_ids)[:L]
    else:
        # best-effort: place the needle as close to the target as possible
        seq = (hay_ids + needle_ids + prompt_ids)[:L]

    # Truncation checks (seq[:L] cuts the tail = prompt side when over budget).
    full_len = len(hay_ids) + len(needle_ids) + len(prompt_ids)
    needle_truncated = full_len > len(seq) and (len(hay_ids) + len(needle_ids)) > len(seq)
    prompt_truncated = full_len > len(seq)
    # The context budget is met only if the final sequence is exactly L tokens
    # (a short corpus yields a short sequence -> budget not met -> invalid).
    budget_met = (len(seq) == L)
    # Needle presence: the needle token run must be a contiguous subsequence of seq.
    needle_start = len(hay_ids) if not fits else hay_before_len
    needle_present = (
        not needle_truncated
        and len(seq) >= needle_start + len(needle_ids)
        and seq[needle_start : needle_start + len(needle_ids)] == needle_ids
    )
    # Prompt placement: the prompt token run must be the tail of seq.
    prompt_at_tail = (
        len(seq) >= len(prompt_ids)
        and seq[-len(prompt_ids):] == prompt_ids
    )
    # actual_depth = needle start position / L (over the full context).
    actual_depth = needle_start / max(1, len(seq))
    return {
        "code": code,
        "needle": needle,
        "needle_ids": needle_ids,
        "prompt_ids": prompt_ids,
        "hay_ids": hay_ids,
        "hay_before_len": hay_before_len,
        "hay_after_len": hay_after_len,
        "fits": fits,
        "haystack_sufficient": haystack_sufficient,
        "budget_met": budget_met,
        "prompt_at_tail": prompt_at_tail,
        "seq": seq,
        "needle_truncated": needle_truncated,
        "prompt_truncated": prompt_truncated,
        "needle_present": needle_present,
        "actual_depth": actual_depth,
        "target_depth": depth,
    }


def run_niah_case(tok: Tokenizer, corpus: str, engine, device: torch.device,
                  L: int, depth: float, seed: int, max_new: int) -> dict:
    """Build and evaluate one (context_length, depth) NIAH case."""
    b = build_niah_input(tok, corpus, L, depth, seed)
    seq = b["seq"]
    # A case is INVALID if: the needle could not be placed at the target depth
    # (fits=False), the corpus was too small to fill the budget
    # (haystack_sufficient=False), the context budget was not met (budget_met=False),
    # the prompt is not at the tail, the needle/prompt was truncated, or the
    # needle is not present in the actual input (benchmark issue, NOT a model answer).
    invalid = (not b["fits"]) or (not b["haystack_sufficient"]) \
        or (not b["budget_met"]) or (not b["prompt_at_tail"]) \
        or b["needle_truncated"] or b["prompt_truncated"] or not b["needle_present"]
    inp = torch.tensor([seq], dtype=torch.long, device=device)
    out = engine.generate(inp, max_new, temperature=None, use_cache=True)
    gen_text = tok.decode(out[0, len(seq):].tolist())
    code_in_gen = b["code"] in gen_text
    if invalid:
        status = "invalid"
    elif code_in_gen:
        status = "correct"
    else:
        status = "wrong"
    return {
        "context_length": L,
        "target_depth": depth,
        "actual_depth": b["actual_depth"],
        "needle": b["needle"],
        "code": b["code"],
        "haystack_tokens": len(b["hay_ids"]),
        "seq_tokens": len(seq),
        "haystack_sufficient": b["haystack_sufficient"],
        "budget_met": b["budget_met"],
        "prompt_at_tail": b["prompt_at_tail"],
        "needle_truncated": b["needle_truncated"],
        "prompt_truncated": b["prompt_truncated"],
        "needle_present": b["needle_present"],
        "seed": seed,
        "generated": gen_text.strip()[:200],
        "status": status,
        "exact_match": status == "correct",
    }


def _aggregate(results: list[dict], key: str) -> dict:
    agg: dict = {}
    for r in results:
        k = r[key]
        a = agg.setdefault(k, {"correct": 0, "wrong": 0, "invalid": 0})
        a[r["status"]] += 1
    for k, a in agg.items():
        scored = a["correct"] + a["wrong"]
        a["accuracy"] = (a["correct"] / scored) if scored else None
        a["n"] = a["correct"] + a["wrong"] + a["invalid"]
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--haystack", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 0.9])
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--out", default="logs/niah.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rope-ext-factor", type=float, default=1.0,
                    help="RoPE context extension factor (1.0 = original, no extension)")
    ap.add_argument("--rope-interpolation", action="store_true",
                    help="use Linear Position Interpolation (else Base-Frequency Scaling)")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # Support both checkpoint formats:
    # 1. Original pretrained (has model_cfg)
    # 2. Standalone Needle-FT (no model_cfg, use config)
    if "model_cfg" in ck:
        mcfg = ck["model_cfg"]
        print(f"Checkpoint format: original pretrained (has model_cfg)", flush=True)
    else:
        from src.config import load_config
        mcfg, _ = load_config("config/dense_129m_lc4096_sft.yaml")
        print(f"Checkpoint format: standalone (no model_cfg, using config)", flush=True)
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    if args.rope_ext_factor != 1.0 or args.rope_interpolation:
        apply_rope_extension(model, args.rope_ext_factor, args.rope_interpolation)
        print(f"RoPE extension: factor={args.rope_ext_factor}, "
              f"interpolation={args.rope_interpolation}", flush=True)
    model.to(device)
    model.eval()
    tok = Tokenizer.from_file(args.tokenizer)
    engine = InferenceEngine(model, device)

    with open(args.haystack, "r", encoding="utf-8", errors="replace") as f:
        corpus = f.read()

    results = []
    for L in args.lengths:
        for depth in args.depths:
            r = run_niah_case(tok, corpus, engine, device, L, depth, args.seed, args.max_new)
            results.append(r)
            print(json.dumps({"L": L, "depth": depth, "status": r["status"],
                             "gen": r["generated"][:80]}), flush=True)

    scored = [r for r in results if r["status"] != "invalid"]
    acc = (sum(r["status"] == "correct" for r in scored) / len(scored)) if scored else None
    out = {
        "accuracy": acc,
        "n": len(results),
        "n_scored": len(scored),
        "n_invalid": sum(r["status"] == "invalid" for r in results),
        "n_correct": sum(r["status"] == "correct" for r in results),
        "n_wrong": sum(r["status"] == "wrong" for r in results),
        "rope_ext_factor": args.rope_ext_factor,
        "rope_interpolation": args.rope_interpolation,
        "by_length": _aggregate(results, "context_length"),
        "by_depth": _aggregate(results, "target_depth"),
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    if acc is not None:
        print(f"NIAH accuracy = {acc:.3f} over {len(scored)} scored "
              f"({len(results) - len(scored)} invalid)", flush=True)
    else:
        print(f"NIAH: all {len(results)} cases invalid", flush=True)


if __name__ == "__main__":
    main()
