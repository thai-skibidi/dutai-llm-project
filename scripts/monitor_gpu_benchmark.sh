#!/usr/bin/env bash
# =============================================================================
# monitor_gpu_benchmark.sh — lightweight, READ-ONLY resource monitor.
#
# Reports (no GPU workload is created; this only queries system state):
#   - System RAM: total / used / available
#   - Per-GPU: VRAM used %, GPU util %, temperature, power, clocks
#   - GPU product names
#   - Processes currently using the GPU(s)
#
# Usage:
#   bash scripts/monitor_gpu_benchmark.sh              # single snapshot
#   bash scripts/monitor_gpu_benchmark.sh --watch 5   # snapshot every 5 s (Ctrl-C to stop)
#   bash scripts/monitor_gpu_benchmark.sh --save /path/to/dir   # also append to a log
#
# Safe-stop guidance (see GPU_BENCHMARK_RUNBOOK.md):
#   - Before a benchmark: confirm the LLM container is stopped and the target
#     GPU(s) show low VRAM% / GPU% and no foreign processes.
#   - After a benchmark: confirm the benchmark process has exited and VRAM%
#     drops back to baseline before starting the next one.
# =============================================================================
set -uo pipefail

WATCH=0
INTERVAL=5
SAVE_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --watch) WATCH=1; shift; INTERVAL="${1:-5}"; [[ "$INTERVAL" == "5" || -z "${1:-}" ]] && shift || true ;;
    --interval) shift; INTERVAL="${1:-5}"; shift ;;
    --save) shift; SAVE_DIR="${1:-}"; shift ;;
    *) shift ;;
  esac
done

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

snapshot() {
  echo "================= SNAPSHOT @ $(ts) ================="
  echo
  echo "--- System RAM ---"
  free -h | sed -n '1,2p'
  echo
  echo "--- GPU summary (rocm-smi) ---"
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi 2>/dev/null | sed -n '1,30p'
  else
    echo "rocm-smi not found"
  fi
  echo
  echo "--- GPU product names ---"
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showproductname 2>/dev/null | grep -E 'GPU\[' || true
  fi
  echo
  echo "--- Processes using the GPU ---"
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showpids 2>/dev/null | grep -E 'GPU|PID|process' || echo "(no GPU processes reported)"
  else
    echo "(rocm-smi unavailable)"
  fi
  echo
  echo "===================================================="
}

if [[ -n "$SAVE_DIR" ]]; then
  mkdir -p "$SAVE_DIR"
  LOGFILE="$SAVE_DIR/monitor_$(date '+%Y%m%d_%H%M%S').log"
  echo "Saving monitor output to: $LOGFILE"
fi

run_once() {
  if [[ -n "$SAVE_DIR" ]]; then
    snapshot | tee -a "$LOGFILE"
  else
    snapshot
  fi
}

if [[ "$WATCH" -eq 1 ]]; then
  echo "Watching every ${INTERVAL}s (Ctrl-C to stop)..."
  while true; do
    run_once
    sleep "$INTERVAL"
  done
else
  run_once
fi
