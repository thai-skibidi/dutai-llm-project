#!/usr/bin/env python3
"""NIAH diagnostic test — distinguish copy-completion vs instruction-following.

4 cases for a checkpoint (default: checkpoints/dense_129m_lc4096_final.pt):
1. Copy completion: "The secret code is CODE-731942.\nThe secret code is"
2. Direct continuation: "The secret code is CODE-731942."
3. Natural-language retrieval: "The secret code is CODE-731942.\nWhat is the secret code?"
4. Original NIAH prompt: "The secret code is CODE-731942. Remember it.\nWhat is the secret code? Answer with the code only."

Same checkpoint, tokenizer, greedy decoding. max_new_tokens=32.
Substring scoring for CODE-731942.

Usage:
  python3 scripts/niah_diagnostic_test.py --checkpoint checkpoints/dense_129m_lc4096_sft_final.pt

Exit code: 0 = all cases run, 1 = error.
"""
import argparse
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

# ---- 0. Parse the command line ----
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default="checkpoints/dense_129m_lc4096_final.pt",
                help="Path to the checkpoint (default: checkpoints/dense_129m_lc4096_final.pt)")
args = ap.parse_args()

# ---- 1. Load the tokenizer and checkpoint ----
print("=== Loading tokenizer and checkpoint ===")
tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

# ---- Determine the model config (support both checkpoint formats) ----
# Format 1 (original pretrained): has 'model_cfg' key.
# Format 2 (standalone SFT): no 'model_cfg' key — load from SFT config file.
if "model_cfg" in ck:
    mcfg = ck["model_cfg"]
    print(f"  Checkpoint format: original pretrained (has model_cfg)")
elif "model" in ck:
    # Standalone SFT checkpoint — load the model config from the SFT config file
    from src.config import load_config
    mcfg, _ = load_config("config/dense_129m_lc4096_sft.yaml")
    print(f"  Checkpoint format: standalone SFT (no model_cfg, loaded from config)")
else:
    print(f"  [ERROR] Checkpoint has neither 'model_cfg' nor 'model' keys.")
    print(f"  [ERROR] Incompatible checkpoint format: {args.checkpoint}")
    sys.exit(1)

# ---- Validate the checkpoint has model weights ----
if "model" not in ck:
    print(f"  [ERROR] Checkpoint has no 'model' key (no weights).")
    print(f"  [ERROR] Incomplete checkpoint: {args.checkpoint}")
    sys.exit(1)

# ---- Validate the weights are finite ----
n_nan = sum(1 for p in ck["model"].values() if torch.isnan(p).any())
n_inf = sum(1 for p in ck["model"].values() if torch.isinf(p).any())
if n_nan > 0 or n_inf > 0:
    print(f"  [ERROR] Checkpoint has NaN/Inf weights (NaN={n_nan}, Inf={n_inf}).")
    print(f"  [ERROR] Corrupted checkpoint: {args.checkpoint}")
    sys.exit(1)

# ---- Instantiate the model and load the weights ----
model = MiniLLM(mcfg)
try:
    model.load_state_dict(ck["model"])
except RuntimeError as e:
    print(f"  [ERROR] Failed to load weights into the model:")
    print(f"  [ERROR] {e}")
    print(f"  [ERROR] The checkpoint architecture may not match the config.")
    sys.exit(1)

# ---- Validate the loaded model has the expected number of parameters ----
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"  Model: {n_params:.1f}M params")
print(f"  Checkpoint: {args.checkpoint}")
print(f"  Weights: {len(ck['model'])} tensors, NaN={n_nan}, Inf={n_inf}")
print()

# ---- 1. Define the 4 cases ----
CODE = "CODE-731942"
MAX_NEW = 32

cases = {
    "1. Copy completion": "The secret code is CODE-731942.\nThe secret code is",
    "2. Direct continuation": "The secret code is CODE-731942.",
    "3. Natural-language retrieval": "The secret code is CODE-731942.\nWhat is the secret code?",
    "4. Original NIAH prompt": "The secret code is CODE-731942. Remember it.\nWhat is the secret code? Answer with the code only.",
}

# ---- 2. Check the actual token count of each input ----
print("=== Input token counts ===")
for name, text in cases.items():
    ids = tok.encode(text, add_special_tokens=False).ids
    print(f"  {name}: {len(ids)} tokens")
print()

# ---- 3. Determine the EOS ID (from the tokenizer's added tokens or vocabulary) ----
EOS_ID = None
try:
    vocab = tok.get_vocab()
    for token in ["<eos>", "</s>", "eos", "EOS"]:
        if token in vocab:
            EOS_ID = vocab[token]
            break
except Exception:
    pass
if EOS_ID is not None:
    print(f"  EOS ID: {EOS_ID} (from tokenizer vocabulary)")
else:
    print(f"  EOS ID: unavailable (not found in tokenizer vocabulary)")
print()

# ---- 4. Run the 4 cases (greedy decoding, substring scoring) ----
print("=== Running the 4 cases (greedy decoding, max_new_tokens=32) ===")
device = torch.device("cuda:0")
model.to(device)
model.eval()
engine = InferenceEngine(model, device)

for name, text in cases.items():
    ids = tok.encode(text, add_special_tokens=False).ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = engine.generate(inp, MAX_NEW, temperature=None, use_cache=True)
    gen_ids = out[0, len(ids):].tolist()
    gen_text = tok.decode(gen_ids, skip_special_tokens=False)
    code_in_gen = CODE in gen_text
    status = "correct" if code_in_gen else "wrong"
    # Check for EOS (early stop)
    if EOS_ID is not None:
        eos_in_gen = EOS_ID in gen_ids
        eos_status = f"EOS in generation: {eos_in_gen}"
    else:
        eos_status = "EOS check: unavailable"
    print(f"  {name}:")
    print(f"    Input: {text!r}")
    print(f"    Input tokens: {len(ids)}")
    print(f"    Generated ({len(gen_ids)} tokens): {gen_text!r}")
    print(f"    Expected: {CODE}")
    print(f"    Scoring: {status}")
    print(f"    {eos_status}")
    print()

print("=== Done ===")
sys.exit(0)
