#!/usr/bin/env bash
# Package 03 — NIAH (Needle-in-a-Haystack) evaluation
# Evaluates NIAH at context 512, 1024, 2048, 4096, with 5 needle positions.
# Runs directly inside the container (no docker exec).
set -uo pipefail
source "$(dirname "$0")/../common.sh"

niah() {
  # Check GPU
  log "Checking GPU (need >= 12GB on each dGPU)..."
  if ! check_gpu 12; then
    log "GPU not available — BLOCKED"
    return 2
  fi
  # Run the evaluation (directly inside the container, working directory /workspace)
  log "Running NIAH evaluation..."
  (cd /workspace && python3 experiments/03_niah/eval_niah.py) 2>&1 | tee -a "$TASK_LOG"
  return $?
}

run_task "niah" "$(dirname "$0")" niah
