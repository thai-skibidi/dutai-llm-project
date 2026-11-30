"""WikiText-2 perplexity evaluation.

Tokenizes the test file with the project's BPE tokenizer, then computes the
cross-entropy over sliding windows of seq_len tokens (no overlap), averaged
over the whole file. Reports PPL = exp(mean_loss).

Usage:
  python3 src/eval/ppl.py --ckpt checkpoints/dense_final.pt \
      --test data/eval/wikitext2/wiki.test.txt \
      --tokenizer data/tokenizer/tokenizer.json
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

# Bootstrap: works both as `python3 src/eval/ppl.py` and `python3 -m src.eval.ppl`
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import ModelConfig
from src.model.model import MiniLLM


def compute_ppl(
    model: MiniLLM,
    tok: Tokenizer,
    text: str,
    seq_len: int,
    device: torch.device,
    precision: str = "fp32",
) -> float:
    model.eval()
    ids = tok.encode(text, add_special_tokens=False).ids
    n = len(ids)
    total_loss = 0.0
    total_tokens = 0
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    with torch.no_grad():
        for start in range(0, n - 1, seq_len):
            chunk = torch.tensor(ids[start : start + seq_len + 1], dtype=torch.long, device=device).unsqueeze(0)
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            if precision in ("bf16", "fp16"):
                with torch.autocast("cuda", dtype=dtype):
                    logits, _ = model(inp, track_stats=False)
            else:
                logits, _ = model(inp, track_stats=False)
            # tgt is already shifted by 1 -> use FULL logits
            assert logits.shape[:2] == tgt.shape, (
                f"shape mismatch: logits {tuple(logits.shape)} vs tgt {tuple(tgt.shape)}"
            )
            loss = F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), tgt.reshape(-1))
            # Weight by the ACTUAL number of tokens in this chunk (not seq_len):
            # the last chunk is partial when n-1 is not divisible by seq_len.
            n_tok = chunk.shape[1] - 1
            total_loss += loss.item() * n_tok
            total_tokens += n_tok
    return math.exp(min(total_loss / max(1, total_tokens), 20))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--precision", default="fp32")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = MiniLLM(ck["model_cfg"])
    model.load_state_dict(ck["model"])
    model.to(device)
    tok = Tokenizer.from_file(args.tokenizer)
    with open(args.test, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    ppl = compute_ppl(model, tok, text, seq_len=1024, device=device, precision=args.precision)
    print(f"TinyStories Test PPL = {ppl:.3f}")


if __name__ == "__main__":
    main()
