#!/usr/bin/env bash
# Package 02 — INT8 Quantization evaluation
# Measures model size, VRAM, throughput, PPL, and output error for INT8-quantized models.
# Runs directly inside the container (no docker exec).
set -uo pipefail
source "$(dirname "$0")/../common.sh"

int8() {
  # Check GPU
  log "Checking GPU (need >= 12GB on each dGPU)..."
  if ! check_gpu 12; then
    log "GPU not available — BLOCKED"
    return 2
  fi
  # Run the evaluation (directly inside the container, working directory /workspace)
  log "Running INT8 evaluation..."
  (cd /workspace && python3 experiments/02_int8/eval_int8.py) 2>&1 | tee -a "$TASK_LOG"
  return $?
}

run_task "int8" "$(dirname "$0")" int8
