#!/usr/bin/env python3
"""NIAH smoke test — 3 cases with the same needle CODE-731942.

A. Short retrieval: needle + question (no haystack).
B. Medium retrieval: needle + 32 tokens TinyStories + question.
C. Long retrieval: needle + 512 tokens TinyStories + question.

Uses the current NIAH prompt format, tokenizer, checkpoint, greedy decoding,
and scoring. No GPU required for the input construction check.

Exit code: 0 = all cases run, 1 = error.
"""
import os
import sys
import torch
from tokenizers import Tokenizer

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.model.model import MiniLLM
from src.generate import InferenceEngine

# ---- 0. Load the tokenizer and checkpoint ----
print("=== Loading tokenizer and checkpoint ===")
tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
ck = torch.load("checkpoints/dense_129m_lc4096_final.pt", map_location="cpu", weights_only=False)
model = MiniLLM(ck["model_cfg"])
model.load_state_dict(ck["model"])
print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
print(f"  Checkpoint: checkpoints/dense_129m_lc4096_final.pt")
print()

# ---- 1. Load the corpus (TinyStories) ----
print("=== Loading corpus (TinyStories) ===")
with open("data/corpus/val.txt", "r", encoding="utf-8", errors="replace") as f:
    corpus = f.read()
print(f"  Corpus: {len(corpus)} characters")
print()

# ---- 2. Define the 3 cases ----
CODE = "CODE-731942"
NEEDLE = f"The secret code is {CODE}. Remember it."
PROMPT = "What is the secret code? Answer with the code only."
MAX_NEW = 16

# Case A: Short retrieval (needle + question, no haystack)
needle_ids = tok.encode(NEEDLE, add_special_tokens=False).ids
prompt_ids = tok.encode(PROMPT, add_special_tokens=False).ids

# Case B: Medium retrieval (needle + 32 tokens TinyStories + question)
# Take 32 tokens from the corpus
corpus_ids = tok.encode(corpus[:200], add_special_tokens=False).ids
hay32 = corpus_ids[:32]

# Case C: Long retrieval (needle + 512 tokens TinyStories + question)
corpus_ids_512 = tok.encode(corpus[:4000], add_special_tokens=False).ids
hay512 = corpus_ids_512[:512]

cases = {
    "A (Short: needle + question)": needle_ids + prompt_ids,
    "B (Medium: needle + 32 tokens + question)": needle_ids + hay32 + prompt_ids,
    "C (Long: needle + 512 tokens + question)": needle_ids + hay512 + prompt_ids,
}

# ---- 3. Check the actual token count of each input ----
print("=== Input token counts ===")
for name, seq in cases.items():
    print(f"  {name}: {len(seq)} tokens")
print()

# ---- 4. Print the prompt after tokenize/decode ----
print("=== Prompt after tokenize/decode ===")
for name, seq in cases.items():
    text = tok.decode(seq, skip_special_tokens=True)
    needle_in_text = NEEDLE in text
    prompt_in_text = PROMPT in text
    print(f"  {name}:")
    print(f"    Needle in text: {needle_in_text}")
    print(f"    Prompt in text: {prompt_in_text}")
    print(f"    Last 100 chars: {text[-100:]}")
    print()

# ---- 5. Run the 3 cases (greedy decoding, current scoring) ----
print("=== Running the 3 cases (greedy decoding) ===")
device = torch.device("cuda:0")
model.to(device)
model.eval()
engine = InferenceEngine(model, device)

for name, seq in cases.items():
    inp = torch.tensor([seq], dtype=torch.long, device=device)
    out = engine.generate(inp, MAX_NEW, temperature=None, use_cache=True)
    gen_text = tok.decode(out[0, len(seq):].tolist())
    code_in_gen = CODE in gen_text
    status = "correct" if code_in_gen else "wrong"
    print(f"  {name}:")
    print(f"    Generated: {gen_text.strip()[:100]}")
    print(f"    Expected: {CODE}")
    print(f"    Scoring: {status}")
    print()

print("=== Done ===")
sys.exit(0)
