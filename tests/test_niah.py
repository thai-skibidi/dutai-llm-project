"""NIAH evaluation tests — verify the haystack actually reaches the requested
token count, the decode offset uses the actual prompt length, and the needle
survives tokenization. Uses a fake tokenizer (fixed char->token ratio) and a
fake engine so no GPU / real checkpoint is needed.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.eval.niah import (
    apply_rope_extension,
    build_haystack_ids,
    build_niah_input,
    run_niah_case,
)
from src.model.rope import RoPE


class FakeTok:
    """Mimics the tokenizers.Tokenizer API with a fixed char->token ratio."""

    def __init__(self, chars_per_token: int = 3):
        self.cpt = chars_per_token

    def encode(self, text, add_special_tokens=False):
        class _R:
            pass
        r = _R()
        r.ids = list(range(len(text) // self.cpt))
        return r

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)


class FakeEngine:
    """Returns a fixed sequence of `n_gen` generated tokens (1000..)."""

    def __init__(self, n_gen: int = 5):
        self.n_gen = n_gen

    def generate(self, prompt_ids, max_new, temperature=None, use_cache=True):
        gen = torch.arange(1000, 1000 + self.n_gen).view(1, -1)
        return torch.cat([prompt_ids, gen], dim=1)


def test_haystack_reaches_target_length():
    """The haystack must actually reach the requested token count (>= 95%),
    not a character estimate. Checked across several context lengths."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000  # large corpus
    for target_len in (100, 500, 1000, 2000):
        rng = random.Random(42)
        ids = build_haystack_ids(tok, corpus, target_len, rng)
        assert len(ids) >= 0.95 * target_len, \
            f"haystack {len(ids)} < 95% of requested {target_len}"
        assert len(ids) <= target_len, \
            f"haystack {len(ids)} > requested {target_len}"


def test_decode_generated_tokens_from_prompt_len():
    """The generated tokens must be decoded from the actual prompt length
    (len(seq)), so all generated tokens are present. build_haystack_ids fills
    the budget (via repeat/expand), so len(seq) == L here; the decode must
    still return all generated tokens (a wrong offset would drop some)."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    engine = FakeEngine(n_gen=5)
    for L in (200, 500, 1000):
        r = run_niah_case(tok, corpus, engine, torch.device("cpu"), L, 0.5, 42, max_new=5)
        # the haystack fills the budget, so the sequence is exactly L tokens
        assert r["seq_tokens"] == L, \
            f"expected seq_tokens == L ({L}), got {r['seq_tokens']}"
        gen = r["generated"]
        for i in range(5):
            assert f"t{1000 + i}" in gen, \
                f"generated token t{1000 + i} missing (wrong decode offset): {gen!r}"


def test_needle_not_truncated():
    """With a large corpus the haystack fills the budget, so the needle must
    not be truncated by seq[:L]."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    engine = FakeEngine(n_gen=5)
    for L in (200, 500, 1000):
        r = run_niah_case(tok, corpus, engine, torch.device("cpu"), L, 0.5, 42, max_new=5)
        assert not r["needle_truncated"], f"needle truncated at L={L}"
        # the haystack should reach the requested length (large corpus)
        assert r["haystack_tokens"] >= 0.95 * max(64, L - 100), \
            f"haystack {r['haystack_tokens']} too short at L={L}"


class CodeTok(FakeTok):
    """FakeTok whose decode() returns a fixed string (the code) for any ids."""

    def __init__(self, code: str, chars_per_token: int = 3):
        super().__init__(chars_per_token=chars_per_token)
        self.code = code

    def decode(self, ids):
        return self.code if len(ids) else ""


def _expected_code(L: int, depth: float, seed: int) -> str:
    rng = random.Random(seed + L * 100 + int(depth * 100))
    return f"CODE-{rng.randint(100000, 999999)}"


def test_rope_base_scaling_factor_semantics():
    """Base-Frequency Scaling, factor=2.0: theta' = theta * 2, so
    inv_freq' = 1/(theta*2)^(i/half). The EXACT meaning: at the SAME position p,
    the angle is divided by ef^(i/half)  ->  a_ext(p) = a_orig(p) / 2^(i/half).
    (This is NOT a position rescaling — that is PI. The two methods use the same
    factor value with DIFFERENT semantics.)"""
    theta = 10000.0
    half = 16
    i = torch.arange(0, half, dtype=torch.float32) / half
    inv_orig = 1.0 / (theta ** i)
    inv_ext = 1.0 / ((theta * 2.0) ** i)
    # angle at the SAME position 4096, original vs extended
    a_ext = 4096.0 * inv_ext
    a_orig = 4096.0 * inv_orig
    expected = a_orig / (2.0 ** i)  # a_ext(p) = a_orig(p) / ef^(i/half), ef=2
    assert torch.allclose(a_ext, expected, atol=1e-3), \
        f"base scaling factor=2 semantics wrong: {a_ext[:4]} vs {expected[:4]}"
    # low-freq band (i=0) is unchanged (2^0=1) — exact check
    assert abs(a_ext[0].item() - a_orig[0].item()) < 1e-3, "i=0 band must be unchanged"
    # factor=1.0 must reproduce the original inv_freq exactly
    rope1 = RoPE(32, theta=theta, ext_factor=1.0)
    assert torch.equal(rope1.inv_freq, inv_orig), "factor=1.0 must equal original inv_freq"
    print("  base scaling factor=2.0 semantics  PASS")


def test_rope_interpolation_factor_semantics():
    """Linear Position Interpolation, factor=2.0: positions are divided by 2 at
    forward time (position 4096 is treated as 2048); inv_freq stays at base
    theta. Verify the stored ext_factor is used (not a no-op)."""
    theta = 10000.0
    rope = RoPE(32, theta=theta, ext_factor=2.0, use_interpolation=True)
    # inv_freq must be from BASE theta (not theta*2)
    half = 16
    i = torch.arange(0, half, dtype=torch.float32) / half
    inv_base = 1.0 / (theta ** i)
    assert torch.equal(rope.inv_freq, inv_base), "PI inv_freq must use base theta"
    # forward with positions [4096] must equal forward of a base-theta RoPE at [2048]
    x = torch.randn(1, 1, 1, 32)
    pos_long = torch.tensor([4096.0])
    pos_half = torch.tensor([2048.0])
    y_pi = rope(x, positions=pos_long)
    rope_base = RoPE(32, theta=theta, ext_factor=1.0)
    y_ref = rope_base(x, positions=pos_half)
    assert torch.allclose(y_pi, y_ref, atol=1e-4), \
        "PI factor=2 at pos 4096 must equal base theta at pos 2048"
    print("  interpolation factor=2.0 semantics  PASS")


def test_rope_factor_semantics_differ_between_methods():
    """The SAME factor value (2.0) has DIFFERENT semantics in the two methods:
    base scaling changes inv_freq (theta*2); PI keeps inv_freq and divides
    positions. Verify they produce DIFFERENT outputs at position 4096 (so the
    factor is not conflated between methods)."""
    theta = 10000.0
    x = torch.randn(1, 1, 1, 32)
    pos = torch.tensor([4096.0])
    rope_bs = RoPE(32, theta=theta, ext_factor=2.0)  # base scaling
    rope_pi = RoPE(32, theta=theta, ext_factor=2.0, use_interpolation=True)
    y_bs = rope_bs(x, positions=pos)
    y_pi = rope_pi(x, positions=pos)
    # both must differ from the ORIGINAL (no extension) at 4096
    rope_orig = RoPE(32, theta=theta, ext_factor=1.0)
    y_orig = rope_orig(x, positions=pos)
    assert not torch.allclose(y_bs, y_orig, atol=1e-3), "base scaling must change output"
    assert not torch.allclose(y_pi, y_orig, atol=1e-3), "PI must change output"
    # and the two methods must differ from each other at the same position
    assert not torch.allclose(y_bs, y_pi, atol=1e-3), \
        "base scaling and PI must differ at the same factor/position"
    print("  factor semantics differ between methods  PASS")


def test_apply_rope_extension_on_model():
    """apply_rope_extension must set the fields correctly on a real (small) model:
    base scaling recomputes inv_freq from theta*factor; PI keeps base inv_freq
    and sets use_interpolation + ext_factor; factor=1.0 reproduces original."""
    from src.config import ModelConfig
    from src.model.model import MiniLLM
    cfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=32,
        intermediate_size=128, vocab_size=100, max_context=64,
        rope_theta=10000.0, rope_ext_factor=1.0, rope_interpolation=False,
        tie_weights=True, n_experts=0,
    )
    model = MiniLLM(cfg)
    rope = model.blocks[0].attn.rope
    inv_orig = rope.inv_freq.clone()
    # base scaling factor 2.0
    apply_rope_extension(model, 2.0, use_interpolation=False)
    assert rope.use_interpolation is False and rope.ext_factor == 2.0
    assert not torch.equal(rope.inv_freq, inv_orig), "base scaling must change inv_freq"
    # PI factor 2.0
    apply_rope_extension(model, 2.0, use_interpolation=True)
    assert rope.use_interpolation is True and rope.ext_factor == 2.0
    assert torch.equal(rope.inv_freq, inv_orig), "PI must keep base inv_freq"
    # factor 1.0 (no extension) must reproduce the original
    apply_rope_extension(model, 1.0, use_interpolation=False)
    assert torch.equal(rope.inv_freq, inv_orig), "factor=1.0 must reproduce original"
    print("  apply_rope_extension on model  PASS")


def test_prompt_truncation_detected():
    """With a tiny context budget the prompt (tail) is truncated -> status must
    be 'invalid' (benchmark issue), NOT scored as a model answer."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    engine = FakeEngine(n_gen=5)
    r = run_niah_case(tok, corpus, engine, torch.device("cpu"), 32, 0.5, 42, max_new=5)
    assert r["prompt_truncated"], f"prompt should be truncated at L=32: {r}"
    assert r["status"] == "invalid", f"expected status 'invalid', got {r['status']}"
    assert not r["exact_match"], "invalid case must not count as exact match"
    print("  prompt truncation detected -> invalid  PASS")


def test_needle_present_in_input():
    """Synthetic sanity: for a valid (non-truncated) case, the needle token run
    must be a contiguous subsequence of the ACTUAL input (after tokenization +
    truncation), and the prompt must be fully present."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    for L in (200, 512, 1000):
        b = build_niah_input(tok, corpus, L, 0.5, 42)
        assert b["needle_present"], f"needle not present in input at L={L}"
        assert not b["needle_truncated"], f"needle truncated at L={L}"
        assert not b["prompt_truncated"], f"prompt truncated at L={L}"
        # the prompt token run must be the tail of seq
        assert b["seq"][-len(b["prompt_ids"]):] == b["prompt_ids"], \
            f"prompt not at tail of seq at L={L}"
    print("  needle present in input (valid cases)  PASS")


def test_status_distinction_correct_wrong_invalid():
    """The status logic must distinguish: 'correct' (code in output), 'wrong'
    (no code, full input seen), 'invalid' (truncated). Verify all three branches."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    # 'wrong': FakeTok decodes to 't{id}' -> code not in output, input valid
    r_wrong = run_niah_case(FakeTok(), corpus, FakeEngine(n_gen=5),
                           torch.device("cpu"), 512, 0.5, 42, max_new=5)
    assert r_wrong["status"] == "wrong", f"expected 'wrong', got {r_wrong['status']}"
    # 'correct': CodeTok decodes to the expected code -> code in output
    code = _expected_code(512, 0.5, 42)
    r_correct = run_niah_case(CodeTok(code), corpus, FakeEngine(n_gen=5),
                             torch.device("cpu"), 512, 0.5, 42, max_new=5)
    assert r_correct["status"] == "correct", f"expected 'correct', got {r_correct['status']}"
    assert r_correct["exact_match"] is True
    # 'invalid': tiny L -> truncation (tested separately, re-verify branch priority)
    r_invalid = run_niah_case(CodeTok(code), corpus, FakeEngine(n_gen=5),
                             torch.device("cpu"), 32, 0.5, 42, max_new=5)
    assert r_invalid["status"] == "invalid", f"expected 'invalid', got {r_invalid['status']}"
    print("  status distinction correct/wrong/invalid  PASS")


def test_needle_inserted_at_target_depth():
    """The needle must be inserted at the TARGET DEPTH (not always at the end).
    For each depth in {0.1, 0.25, 0.5, 0.75, 0.9}, actual_depth (needle start /
    L, over the full context) must be close to target_depth (tolerance 0.02).
    Also: the needle must NOT be at the very end (it must have haystack after
    it for depth < 0.9), and the prompt must be at the tail."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    L = 1000
    for depth in (0.1, 0.25, 0.5, 0.75, 0.9):
        b = build_niah_input(tok, corpus, L, depth, 42)
        assert b["fits"], f"needle should fit at depth {depth}, L={L}"
        assert b["needle_present"], f"needle not present at depth {depth}"
        assert not b["needle_truncated"], f"needle truncated at depth {depth}"
        assert not b["prompt_truncated"], f"prompt truncated at depth {depth}"
        # actual_depth close to target_depth
        assert abs(b["actual_depth"] - depth) < 0.02, \
            f"actual_depth {b['actual_depth']:.3f} not close to target {depth}"
        # the needle must be followed by the prompt at the tail
        assert b["seq"][-len(b["prompt_ids"]):] == b["prompt_ids"], \
            f"prompt not at tail at depth {depth}"
        # for depth < 0.9 there must be haystack AFTER the needle
        if depth < 0.9:
            assert b["hay_after_len"] > 0, \
                f"no haystack after needle at depth {depth} (hay_after_len={b['hay_after_len']})"
    print("  needle inserted at target depth (0.1/0.25/0.5/0.75/0.9)  PASS")


def test_depth_positions_are_distinct():
    """Different depths must produce DIFFERENT needle positions (the old bug put
    the needle at the same end position for all depths). Verify the needle start
    positions are strictly increasing with depth."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    L = 1000
    positions = []
    for depth in (0.1, 0.25, 0.5, 0.75, 0.9):
        b = build_niah_input(tok, corpus, L, depth, 42)
        positions.append(b["hay_before_len"])
    assert positions == sorted(positions), \
        f"needle positions not increasing with depth: {positions}"
    assert len(set(positions)) == len(positions), \
        f"needle positions not distinct: {positions}"
    print(f"  depth positions distinct & increasing: {positions}  PASS")


def test_needle_not_at_end_for_low_depth():
    """For a low depth (0.1), the needle must be near the START, not the end.
    The old bug placed the needle at the end (depth ~1.0) regardless of target."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000
    b = build_niah_input(tok, corpus, 1000, 0.1, 42)
    # the needle start must be near 0.1 * L, NOT near the end (~0.9+ * L)
    assert b["actual_depth"] < 0.2, \
        f"depth 0.1 needle at {b['actual_depth']:.3f} (should be < 0.2, not at the end)"
    print("  low-depth needle near start (not at end)  PASS")


def test_short_corpus_marked_invalid():
    """If the corpus is EMPTY, build_haystack_ids returns 0 tokens (NO
    repetition). The case must be marked INVALID (haystack_sufficient=False,
    budget_met=False), NOT scored as a model answer. The needle format / prompt
    / exact-match criteria are unchanged."""
    tok = FakeTok(chars_per_token=3)
    empty_corpus = ""  # empty corpus -> 0 tokens
    engine = FakeEngine(n_gen=5)
    r = run_niah_case(tok, empty_corpus, engine, torch.device("cpu"), 512, 0.5, 42, max_new=5)
    assert r["haystack_sufficient"] is False, \
        f"haystack should be insufficient for an empty corpus: {r}"
    assert r["budget_met"] is False, \
        f"context budget should not be met for an empty corpus: {r}"
    assert r["status"] == "invalid", \
        f"expected status 'invalid' (insufficient corpus), got {r['status']}"
    assert not r["exact_match"], "invalid case must not count as exact match"
    # the needle format is unchanged (criteria preserved)
    assert r["needle"].startswith("The secret code is CODE-") and \
        r["needle"].endswith(". Remember it."), f"needle format changed: {r['needle']}"
    print("  empty corpus -> invalid (not scored)  PASS")


def test_short_nonempty_corpus_marked_invalid():
    """A NON-EMPTY but very short corpus (too few tokens for the budget) must
    NOT be repeated to fabricate length. build_haystack_ids returns the actual
    (fewer) tokens, so the case is marked INVALID (haystack_sufficient=False)."""
    tok = FakeTok(chars_per_token=3)
    # 16 chars -> 5 tokens (16 // 3). Far below a 512-token budget.
    short_corpus = "abc def ghi jkl "
    expected_tokens = len(short_corpus) // 3  # 5
    engine = FakeEngine(n_gen=5)
    r = run_niah_case(tok, short_corpus, engine, torch.device("cpu"), 512, 0.5, 42, max_new=5)
    assert r["haystack_sufficient"] is False, \
        f"haystack should be insufficient for a short corpus (no repeat): {r}"
    assert r["budget_met"] is False, \
        f"context budget should not be met for a short corpus: {r}"
    assert r["status"] == "invalid", \
        f"expected status 'invalid' (insufficient corpus), got {r['status']}"
    # the haystack must be the ACTUAL corpus tokens (5), NOT a repeated 512
    assert r["haystack_tokens"] == expected_tokens, \
        f"haystack should be the actual corpus tokens ({expected_tokens}), " \
        f"got {r['haystack_tokens']} (repeat?)"
    print("  short non-empty corpus -> invalid (no repeat)  PASS")


def test_large_corpus_budget_met():
    """With a large corpus, the haystack fills the budget: budget_met=True,
    haystack_sufficient=True, prompt at tail, status scored (not invalid)."""
    tok = FakeTok(chars_per_token=3)
    corpus = "lorem ipsum dolor sit amet " * 5000  # large corpus
    engine = FakeEngine(n_gen=5)
    for L in (200, 512, 1000):
        r = run_niah_case(tok, corpus, engine, torch.device("cpu"), L, 0.5, 42, max_new=5)
        assert r["haystack_sufficient"] is True, f"haystack should be sufficient at L={L}"
        assert r["budget_met"] is True, f"budget should be met at L={L}"
        assert r["prompt_at_tail"] is True, f"prompt should be at tail at L={L}"
        assert r["status"] != "invalid", f"should not be invalid at L={L}: {r['status']}"
    print("  large corpus -> budget met, prompt at tail, scored  PASS")


if __name__ == "__main__":
    test_haystack_reaches_target_length()
    test_decode_generated_tokens_from_prompt_len()
    test_needle_not_truncated()
    test_rope_base_scaling_factor_semantics()
    test_rope_interpolation_factor_semantics()
    test_rope_factor_semantics_differ_between_methods()
    test_apply_rope_extension_on_model()
    test_prompt_truncation_detected()
    test_needle_present_in_input()
    test_status_distinction_correct_wrong_invalid()
    test_needle_inserted_at_target_depth()
    test_depth_positions_are_distinct()
    test_needle_not_at_end_for_low_depth()
    test_short_corpus_marked_invalid()
    test_short_nonempty_corpus_marked_invalid()
    test_large_corpus_budget_met()
    print("NIAH: all tests passed")
