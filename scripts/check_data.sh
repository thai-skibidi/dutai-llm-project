#!/usr/bin/env bash
# Check what data is available in data/raw/
set -e
cd "$(dirname "$0")/.."
docker exec dutai-llm bash -c "cd /workspace && python3 src/data/ingest_local.py --check"
