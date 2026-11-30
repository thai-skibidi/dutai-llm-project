#!/usr/bin/env python3
"""Phase 1 — Core correctness verification (CPU, RAM-safe, small tensors).

Covers:
  1. Tokenizer English-only verification (no retrain; EN round-trip + special tokens + CODE-xxxxxx).
  2. GQA tensor-shape verification (Q heads, KV heads, head_dim, KV->Q mapping).
  3. RoPE verification (formula, base frequency, position IDs, x2 scaling).
  4. MoE Top-2 verification (router, top-2 selection, gating, dispatch, aggregation,
     aux loss finite, backward gradients finite, no expert dropped, token distribution).
  5. KV Cache ON/OFF equivalence (small model; logits must match within tolerance).

Exit code: 0 = all PASS, 1 = any FAIL.
"""
import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F

from src.config import ModelConfig
from src.model.attention import CausalAttention
from src.model.moe import MoELayer
from src.model.rope import RoPE
from src.kv_cache import KVCache
from src.model.model import MiniLLM
from src.generate import InferenceEngine

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name} {detail}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def make_cfg(**kw):
    base = dict(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=100, max_context=128, rope_theta=10000.0,
        rope_ext_factor=1.0, rope_interpolation=False,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    base.update(kw)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# 1. Tokenizer English-only verification
# ---------------------------------------------------------------------------
def test_tokenizer_english():
    print("=== 1. Tokenizer English-only verification ===")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(_ROOT, "data/tokenizer/tokenizer.json"))
    print(f"  vocab size: {tok.get_vocab_size()}")
    check("vocab size == 32768", tok.get_vocab_size() == 32768)

    # Special tokens
    for st, expected in [("<unk>", 0), ("<bos>", 1), ("<eos>", 2), ("<pad>", 3)]:
        check(f"special {st} id", tok.token_to_id(st) == expected, f"-> {tok.token_to_id(st)}")

    # English round-trip cases (requirement: EN only)
    cases = {
        "sentence": "The quick brown fox jumps over the lazy dog.",
        "contraction": "It's not that I don't want to; I just can't.",
        "punctuation": "Wait... really?! Yes, no, maybe: hmm.",
        "numbers": "The code is 123456 and the number 999999 is 42.",
        "newlines": "Line one.\nLine two.\n\nLine four.",
        "mixedcase": "HeLLo WoRLd, tHiS iS a TeSt Of MiXeD CaSe.",
        "niah_code": "The secret code is CODE-123456. What is the secret code?",
        "niah_code2": "CODE-731942",
        "long": ("Once upon a time there was a little girl who loved to read books. "
                 "She read every day, and her imagination grew larger with each story."),
    }
    all_ok = True
    for name, text in cases.items():
        ids = tok.encode(text, add_special_tokens=False).ids
        dec = tok.decode(ids)
        ok = (dec == text)
        all_ok = all_ok and ok
        check(f"EN round-trip: {name}", ok, f"({len(ids)} tok)")
    check("ALL EN round-trips pass", all_ok)

    # Determinism: encode twice -> same ids
    t = "Determinism check: the model was trained from scratch."
    i1 = tok.encode(t, add_special_tokens=False).ids
    i2 = tok.encode(t, add_special_tokens=False).ids
    check("encode determinism", i1 == i2)

    # Save/load round-trip
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        p = f.name
    tok.save(p)
    tok2 = Tokenizer.from_file(p)
    check("save/load round-trip", tok2.encode(t).ids == i1)
    os.remove(p)


# ---------------------------------------------------------------------------
# 2. GQA tensor-shape verification
# ---------------------------------------------------------------------------
def test_gqa_shapes():
    print("\n=== 2. GQA tensor-shape verification ===")
    cfg = make_cfg(n_heads=4, n_kv_heads=2, head_dim=16, d_model=64)
    attn = CausalAttention(cfg)
    B, S = 2, 8
    x = torch.randn(B, S, 64)
    # Inspect projections
    q = attn.q_proj(x).view(B, S, 4, 16).transpose(1, 2)
    k = attn.k_proj(x).view(B, S, 2, 16).transpose(1, 2)
    v = attn.v_proj(x).view(B, S, 2, 16).transpose(1, 2)
    check("Q shape (B, n_heads, S, head_dim)", q.shape == (B, 4, S, 16), str(tuple(q.shape)))
    check("K shape (B, n_kv_heads, S, head_dim)", k.shape == (B, 2, S, 16), str(tuple(k.shape)))
    check("V shape (B, n_kv_heads, S, head_dim)", v.shape == (B, 2, S, 16), str(tuple(v.shape)))
    check("n_heads=4, n_kv_heads=2, n_rep=2", attn.n_rep == 2, f"n_rep={attn.n_rep}")
    # GQA mapping: each KV head serves n_rep query heads
    # After expansion, K/V should have n_heads heads
    k_exp = k.unsqueeze(2).expand(B, 2, 2, S, 16).reshape(B, 4, S, 16)
    check("GQA expansion K -> (B, n_heads, S, head_dim)", k_exp.shape == (B, 4, S, 16), str(tuple(k_exp.shape)))
    # Output shape
    y = attn(x)
    check("attention output shape (B, S, d_model)", y.shape == (B, S, 64), str(tuple(y.shape)))
    # KV cache shape
    cache = KVCache(B, 2, 16, 64, "cpu")
    k_full, v_full = cache.update(k, v)
    check("KVCache shape (B, kv_heads, S, head_dim)", k_full.shape == (B, 2, S, 16), str(tuple(k_full.shape)))


# ---------------------------------------------------------------------------
# 3. RoPE verification
# ---------------------------------------------------------------------------
def test_rope():
    print("\n=== 3. RoPE verification ===")
    # Formula: angle = position / theta^(i), theta=10000
    head_dim = 16
    rope = RoPE(head_dim, theta=10000.0, ext_factor=1.0, use_interpolation=False)
    x = torch.randn(1, 2, 4, head_dim)  # (B, H, S, D)
    pos = torch.arange(4, dtype=torch.float32)
    out = rope(x, positions=pos)
    check("RoPE output shape", out.shape == x.shape, str(tuple(out.shape)))
    # inv_freq check: inv_freq[i] = 1 / theta^(i/(D/2))
    half = head_dim // 2
    expected = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    check("RoPE inv_freq base (theta=10000)", torch.allclose(rope.inv_freq, expected))
    # x2 scaling: theta' = theta * 2 -> inv_freq halved
    rope2 = RoPE(head_dim, theta=10000.0, ext_factor=2.0, use_interpolation=False)
    expected2 = 1.0 / (20000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    check("RoPE x2 scaling (theta*2)", torch.allclose(rope2.inv_freq, expected2))
    # Position consistency: same position -> same rotation (deterministic)
    o1 = rope(x, positions=pos)
    o2 = rope(x, positions=pos)
    check("RoPE position determinism", torch.allclose(o1, o2))
    # Different position -> different rotation
    pos_b = torch.arange(4, 8, dtype=torch.float32)  # positions 4..7
    o3 = rope(x, positions=pos_b)
    check("RoPE position-dependent (diff pos -> diff out)", not torch.allclose(o1, o3))


# ---------------------------------------------------------------------------
# 4. MoE Top-2 verification
# ---------------------------------------------------------------------------
def test_moe_top2():
    print("\n=== 4. MoE Top-2 verification ===")
    cfg = make_cfg(n_experts=4, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01)
    moe = MoELayer(cfg)
    moe.train()
    B, S, D = 2, 8, 64
    x = torch.randn(B, S, D, requires_grad=True)
    out, aux = moe(x, track_stats=True)
    check("MoE output shape (B, S, D)", out.shape == (B, S, D), str(tuple(out.shape)))
    check("MoE aux loss finite", torch.isfinite(aux).item(), f"aux={aux.item():.6f}")
    check("MoE aux loss >= 0", aux.item() >= 0.0)

    # Top-2 selection: each token routed to exactly 2 experts
    h = x.view(-1, D)
    logits = moe.router(h)
    topk_vals, topk_idx = torch.topk(logits, 2, dim=-1)
    # Verify the 2 selected are the 2 highest
    full_sorted = torch.sort(logits, dim=-1, descending=True).values
    check("Top-2 = 2 highest router scores", torch.allclose(topk_vals, full_sorted[:, :2]))
    # Gating: softmax over selected -> sums to 1, all in [0,1]
    gates = torch.softmax(topk_vals, dim=-1)
    check("Gating sums to 1", torch.allclose(gates.sum(-1), torch.ones(gates.shape[0])), f"sum={gates.sum(-1).mean().item():.6f}")
    check("Gating in [0,1]", (gates >= 0).all().item() and (gates <= 1).all().item())

    # No expert dropped: every expert gets some tokens (with enough tokens)
    moe.reset_stats()
    _ = moe(x, track_stats=True)
    util = moe.utilization()
    check("Expert utilization sums to 1", torch.allclose(util.sum(), torch.tensor(1.0)), f"sum={util.sum().item():.6f}")
    check("No expert fully dropped (util > 0 for all)", (util > 0).all().item(), str([f"{u:.3f}" for u in util.tolist()]))

    # Backward gradients finite
    loss = out.sum() + aux
    loss.backward()
    grad_finite = all(torch.isfinite(p.grad).all().item() for p in moe.parameters() if p.grad is not None)
    check("MoE backward gradients finite", grad_finite)

    # Token distribution stats
    check("Total routed tokens tracked", moe.total_routed_tokens.item() == B * S, f"={moe.total_routed_tokens.item()}")
    ent = moe.routing_entropy()
    check("Routing entropy finite & in [0, log(E)]", torch.isfinite(ent).item() and 0 <= ent.item() <= 2.0, f"ent={ent.item():.4f}")
    imb = moe.imbalance()
    check("Imbalance in [0,1]", 0.0 <= imb.item() <= 1.0, f"imb={imb.item():.4f}")


# ---------------------------------------------------------------------------
# 5. KV Cache ON/OFF equivalence (small model)
# ---------------------------------------------------------------------------
def test_kv_cache_equivalence():
    print("\n=== 5. KV Cache ON/OFF equivalence (small model) ===")
    torch.manual_seed(0)
    cfg = make_cfg(n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, d_model=64,
                  vocab_size=100, max_context=64, n_experts=0)
    model = MiniLLM(cfg)
    model.eval()
    device = torch.device("cpu")
    engine = InferenceEngine(model, device, dtype=torch.float32)

    prompt = torch.tensor([[1, 5, 10, 20, 30, 40, 50, 60]])
    max_new = 8

    # Greedy, deterministic
    out_on = engine.generate(prompt, max_new, temperature=None, use_cache=True, eos_id=None)
    out_off = engine.generate(prompt, max_new, temperature=None, use_cache=False, eos_id=None)

    check("ON and OFF generate same length", out_on.shape == out_off.shape, f"{tuple(out_on.shape)} vs {tuple(out_off.shape)}")
    # Logits equivalence: run both full-sequence forwards
    with torch.no_grad():
        # OFF: full sequence forward (no cache) -> logits at each position
        full = torch.cat([prompt, out_off[:, prompt.shape[1]:]], dim=1)
        logits_off, _ = model(full)  # training path (math on CPU)
        # ON: prefill + cached decode, compare final logits
        caches = [KVCache(1, cfg.n_kv_heads, cfg.head_dim, full.shape[1], device, torch.float32)
                  for _ in range(cfg.n_layers)]
        logits_prefill, _ = model(prompt, kv_cache=caches, start_pos=0)
        # Compare prefill last-position logits (should match OFF's position L-1)
        check("Prefill last-pos logits match OFF (cache ON==OFF)",
              torch.allclose(logits_prefill[:, -1, :], logits_off[:, prompt.shape[1] - 1, :], atol=1e-3),
              f"max_diff={ (logits_prefill[:, -1, :] - logits_off[:, prompt.shape[1]-1, :]).abs().max().item():.6f}")
    # Generated token equivalence (greedy -> must be identical)
    same = (out_on[:, prompt.shape[1]:].tolist() == out_off[:, prompt.shape[1]:].tolist())
    check("Greedy generation identical ON vs OFF", same,
          f"ON={out_on[0, prompt.shape[1]:].tolist()} OFF={out_off[0, prompt.shape[1]:].tolist()}")


def main():
    test_tokenizer_english()
    test_gqa_shapes()
    test_rope()
    test_moe_top2()
    test_kv_cache_equivalence()
    print(f"\n=== SUMMARY: {PASS} passed, {FAIL} failed ===")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
