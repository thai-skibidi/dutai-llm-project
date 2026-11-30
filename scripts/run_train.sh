#!/usr/bin/env bash
# Launch official training (single GPU). Usage: ./scripts/run_train.sh <dense|moe4|moe8>
set -e
cd "$(dirname "$0")/.."
CFG=${1:-dense}
docker exec -d dutai-llm bash -c "cd /workspace && \
  python3 src/train.py --config config/$CFG.yaml 2>&1 | tee -a logs/train_${CFG}.log"
echo "training $CFG started in background (logs/train_${CFG}.log)"
