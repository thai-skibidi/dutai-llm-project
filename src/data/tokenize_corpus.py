"""Tokenize a plain-text corpus with the trained BPE tokenizer -> .bin (uint32).

Streams the text in chunks; writes one uint32 token id per token.
Also writes a .meta.json with the exact token count.

Usage:
  python3 src/data/tokenize_corpus.py --text data/corpus/train.txt \
      --tokenizer data/tokenizer/tokenizer.json --out data/tokenized/train.bin
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from tokenizers import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=1_000_000, help="chars per chunk")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    total = 0
    with open(args.text, "r", encoding="utf-8", errors="replace") as fin, open(args.out, "wb") as fout:
        while True:
            chunk = fin.read(args.chunk_size)
            if not chunk:
                break
            ids = tok.encode(chunk).ids
            arr = np.array(ids, dtype=np.uint32)
            fout.write(arr.tobytes())
            total += len(ids)
            print(f"  tokens so far: {total}", flush=True)
    with open(args.out + ".meta.json", "w") as f:
        json.dump({"tokens": total, "source": args.text}, f)
    print(f"DONE total_tokens={total}")


if __name__ == "__main__":
    main()
