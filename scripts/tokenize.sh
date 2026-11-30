#!/usr/bin/env bash
# Tokenize the corpus with the trained tokenizer -> .bin files
set -e
cd "$(dirname "$0")/.."
docker exec dutai-llm bash -c "cd /workspace && \
  python3 src/data/tokenize_corpus.py --text data/corpus/train.txt --tokenizer data/tokenizer/tokenizer.json --out data/tokenized/train.bin && \
  python3 src/data/tokenize_corpus.py --text data/corpus/val.txt --tokenizer data/tokenizer/tokenizer.json --out data/tokenized/val.bin"
