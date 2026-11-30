#!/usr/bin/env bash
# Build the corpus from data/raw/ (run after the user transfers the data)
set -e
cd "$(dirname "$0")/.."
docker exec dutai-llm bash -c "cd /workspace && python3 src/data/ingest_local.py"
