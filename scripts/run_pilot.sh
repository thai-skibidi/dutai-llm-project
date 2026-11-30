#!/usr/bin/env bash
# Run the pilot: smoke -> warmup -> benchmark -> soak
# Usage: ./scripts/run_pilot.sh <dense|moe4|moe8>
set -e
cd "$(dirname "$0")/.."
CFG=${1:-dense}
docker exec dutai-llm bash -c "cd /workspace && \
  python3 src/pilot.py --config config/$CFG.yaml --mode smoke --report logs/pilot_${CFG}_smoke.json && \
  python3 src/pilot.py --config config/$CFG.yaml --mode warmup --steps 100 --report logs/pilot_${CFG}_warmup.json && \
  python3 src/pilot.py --config config/$CFG.yaml --mode benchmark --steps 300 --report logs/pilot_${CFG}_benchmark.json && \
  python3 src/pilot.py --config config/$CFG.yaml --mode soak --minutes 45 --report logs/pilot_${CFG}_soak.json"
