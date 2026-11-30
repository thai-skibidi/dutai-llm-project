#!/usr/bin/env bash
# Train the BPE tokenizer (vocab 32768) on the training corpus
set -e
cd "$(dirname "$0")/.."
docker exec dutai-llm bash -c "cd /workspace && python3 src/tokenizer/train_tokenizer.py --text data/corpus/train.txt --out data/tokenizer/tokenizer.json --vocab-size 32768"
