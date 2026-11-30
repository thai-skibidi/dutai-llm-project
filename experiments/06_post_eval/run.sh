#!/usr/bin/env bash
# Package 06 — Post-training Evaluation
# Evaluates the post-LC model: PPL before/after LC, NIAH before/after LC, KV cache,
# prefill/decode throughput, VRAM by context length, baseline vs LC comparison.
# Runs directly inside the container (no docker exec).
set -uo pipefail
source "$(dirname "$0")/../common.sh"

post_eval() {
  # Check GPU
  log "Checking GPU (need >= 12GB on each dGPU)..."
  if ! check_gpu 12; then
    log "GPU not available — BLOCKED"
    return 2
  fi
  # Run the evaluation (directly inside the container, working directory /workspace)
  log "Running Post-training Evaluation..."
  (cd /workspace && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python3 experiments/06_post_eval/eval_post.py) 2>&1 | tee -a "$TASK_LOG"
  return $?
}

run_task "post_eval" "$(dirname "$0")" post_eval
