#!/usr/bin/env bash
# Package 01 — Dense vs MoE comparison
# Evaluates Dense 129M and MoE4: PPL, throughput, VRAM, MoE routing stats.
# Runs directly inside the container (no docker exec).
set -uo pipefail
source "$(dirname "$0")/../common.sh"

dense_moe() {
  # Check GPU
  log "Checking GPU (need >= 12GB on each dGPU)..."
  if ! check_gpu 12; then
    log "GPU not available — BLOCKED"
    return 2
  fi
  # Run the evaluation (directly inside the container, working directory /workspace)
  log "Running Dense vs MoE evaluation..."
  (cd /workspace && python3 experiments/01_dense_moe/eval_dense_moe.py) 2>&1 | tee -a "$TASK_LOG"
  return $?
}

run_task "dense_moe" "$(dirname "$0")" dense_moe
