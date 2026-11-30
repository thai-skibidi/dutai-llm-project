"""Train a byte-level BPE tokenizer (vocab 32768) on the training corpus.

Uses the `tokenizers` library (Rust) for the BPE algorithm, with a fully
custom configuration: byte-level pre-tokenization, special tokens, merge
limits. The trained tokenizer is saved as tokenizer.json and can be reloaded
at inference time.

Usage:
  python3 src/tokenizer/train_tokenizer.py \
      --text data/corpus/train.txt --out data/tokenizer/tokenizer.json
"""
from __future__ import annotations

import argparse

from tokenizers import Tokenizer
from tokenizers import decoders as tdec
from tokenizers import models as tmodels
from tokenizers import pre_tokenizers as tpre
from tokenizers import trainers as ttrainers

SPECIAL_TOKENS = ["<unk>", "<bos>", "<eos>", "<pad>"]


def train(texts, vocab_size: int = 32768, out_path: str = "data/tokenizer/tokenizer.json") -> Tokenizer:
    tok = Tokenizer(tmodels.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = tpre.ByteLevel(add_prefix_space=False)
    tok.decoder = tdec.ByteLevel()  # strip the Ġ byte-level space marker on decode
    trainer = ttrainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer)
    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    return tok


def iter_chunks(path: str, chunk_size: int = 1_000_000):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="training text file (NOT the eval split)")
    ap.add_argument("--out", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=32768)
    args = ap.parse_args()

    tok = train(iter_chunks(args.text), vocab_size=args.vocab_size, out_path=args.out)
    print(f"Saved tokenizer to {args.out}")
    print(f"Vocab size: {tok.get_vocab_size()}")
    print(f"Special tokens: {[(t, tok.token_to_id(t)) for t in SPECIAL_TOKENS]}")


if __name__ == "__main__":
    main()
