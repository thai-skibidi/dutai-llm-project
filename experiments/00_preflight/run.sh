#!/usr/bin/env bash
# Package 00 — Preflight
# Checks: Python3, PyTorch, GPU/VRAM, RAM/disk, checkpoint/dataset/tokenizer.
# Runs directly inside the container (no docker exec).
# Does NOT free the GPU or stop any process.
set -uo pipefail
source "$(dirname "$0")/../common.sh"

preflight() {
  local ok=1

  # 1. Python3
  log "1. Python3"
  if command -v python3 > /dev/null 2>&1; then
    local pyver
    pyver=$(python3 --version 2>&1)
    log "   $pyver: OK"
  else
    log "   Python3: FAIL (not found)"
    ok=0
  fi

  # 2. GPU VRAM (need >= 12GB on each dGPU)
  log "2. GPU VRAM (need >= 12GB on each dGPU)"
  if check_gpu 12; then
    log "   GPU: OK"
  else
    log "   GPU: FAIL (insufficient VRAM)"
    ok=0
  fi

  # 3. RAM and disk
  log "3. RAM and disk"
  local ram disk
  ram=$(free -g | awk '/^Mem:/{print $7}' 2>/dev/null)
  disk=$(df -BG /workspace | awk 'NR==2{print $4}' 2>/dev/null)
  if [ -z "$ram" ]; then
    log "   RAM: FAIL (could not read)"
    ok=0
  else
    log "   RAM available: ${ram} GB"
    if [[ "$ram" =~ ^[0-9]+$ ]] && [ "$ram" -lt 4 ]; then
      log "   RAM: FAIL (< 4GB)"
      ok=0
    fi
  fi
  if [ -z "$disk" ]; then
    log "   Disk: FAIL (could not read)"
    ok=0
  else
    log "   Disk free: ${disk}"
  fi

  # 4. Checkpoints
  log "4. Checkpoints"
  for ck in dense_129m_best.pt moe4_best.pt dense_129m_best_int8.pt moe4_best_int8.pt; do
    if [ -f "/workspace/checkpoints/$ck" ]; then
      log "   $ck: OK"
    else
      log "   $ck: MISSING"
      ok=0
    fi
  done

  # 5. Dataset and tokenizer
  log "5. Dataset and tokenizer"
  for f in data/corpus/train.txt data/corpus/val.txt data/corpus/test.txt data/tokenizer; do
    if [ -e "/workspace/$f" ]; then
      log "   $f: OK"
    else
      log "   $f: MISSING"
      ok=0
    fi
  done

  # 6. Dependencies (PyTorch)
  log "6. Dependencies (PyTorch)"
  local deps
  deps=$(cd /workspace && python3 -c 'import torch, numpy; print(torch.__version__)' 2>&1)
  if [ -n "$deps" ] && ! echo "$deps" | grep -qi "error\|traceback\|no module"; then
    log "   torch: $deps"
  else
    log "   torch: FAIL (import failed: $deps)"
    ok=0
  fi

  return $(( 1 - ok ))
}

run_task "preflight" "$(dirname "$0")" preflight
