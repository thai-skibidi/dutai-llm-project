#!/usr/bin/env bash
# Package 05 — LC Training
# Runs the pilot (100 optimizer steps), checks loss/gradient/optimizer/resume,
# then (if the pilot PASSes) runs the LC fine-tuning (15,000 steps).
# Runs directly inside the container (no docker exec).
set -uo pipefail
source "$(dirname "$0")/../common.sh"

lc_training() {
  # Check GPU
  log "Checking GPU (need >= 12GB on each dGPU)..."
  if ! check_gpu 12; then
    log "GPU not available — BLOCKED"
    return 2
  fi

  # Phase 1: Pilot (100 optimizer steps)
  log "Phase 1: Running LC pilot (100 optimizer steps)..."
  (cd /workspace && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 bash scripts/run_lc_pilot.sh) 2>&1 | tee -a "$TASK_LOG"
  local pilot_rc=$?
  if [ $pilot_rc -ne 0 ]; then
    log "Pilot FAILED (exit $pilot_rc) — NOT running the fine-tuning"
    return $pilot_rc
  fi

  # Check the pilot result
  if grep -q 'RESULT=DONE' /workspace/logs/lc_pilot_result.txt 2>/dev/null; then
    log "Pilot PASS — running the fine-tuning (15,000 steps)..."
  else
    log "Pilot did not complete (no RESULT=DONE marker) — NOT running the fine-tuning"
    return 1
  fi

  # Phase 2: LC fine-tuning (15,000 steps)
  log "Phase 2: Running LC fine-tuning (15,000 steps)..."
  (cd /workspace && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python3 scripts/lc_pilot.py --finetune) 2>&1 | tee -a "$TASK_LOG"
  local ft_rc=$?
  if [ $ft_rc -eq 0 ]; then
    log "Fine-tuning complete"
    return 0
  else
    log "Fine-tuning FAILED (exit $ft_rc)"
    return $ft_rc
  fi
}

run_task "lc_training" "$(dirname "$0")" lc_training
