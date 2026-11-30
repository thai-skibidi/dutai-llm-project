#!/usr/bin/env bash
# Package 04 — Long Context evaluation
# Evaluates the long-context model (RoPE scaling factor 2, seq_len 4096, EFFICIENT_ATTENTION,
# KV cache, prefill/decode benchmark, VRAM/RAM/throughput).
# Runs directly inside the container (no docker exec).
set -uo pipefail
source "$(dirname "$0")/../common.sh"

long_context() {
  # Check GPU
  log "Checking GPU (need >= 12GB on each dGPU)..."
  if ! check_gpu 12; then
    log "GPU not available — BLOCKED"
    return 2
  fi
  # Run the evaluation (directly inside the container, working directory /workspace)
  log "Running Long Context evaluation..."
  (cd /workspace && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python3 experiments/04_long_context/eval_long_context.py) 2>&1 | tee -a "$TASK_LOG"
  return $?
}

run_task "long_context" "$(dirname "$0")" long_context
