#!/usr/bin/env bash
# Common helper for experiment packages.
# Usage: source experiments/common.sh
# Provides: log(), status(), write_result(), check_gpu()

# Write a line to the task log and stdout
log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$TASK_LOG"
}

# Record the task status (PASS/FAIL/BLOCKED)
status() {
  echo "$1" > "$TASK_STATUS"
  log "STATUS: $1"
}

# Write the result JSON
write_result() {
  local status="$1"
  local extra="$2"
  cat > "$TASK_RESULT" <<EOF
{
  "task": "$TASK_NAME",
  "status": "$status",
  "start_time": "$TASK_START",
  "end_time": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "log": "$TASK_LOG",
  $extra
}
EOF
}

# Check GPU availability (need >= MIN_FREE_GB free on each dGPU: GPU 0 and 1).
# GPU 2 (iGPU) is ignored.
# Compatible with both environments:
#   - Host: uses `docker exec "$LLM_CONTAINER" rocm-smi ...` (docker is available).
#   - Container: uses `rocm-smi ...` directly (docker is NOT available).
# Detection: if `docker` is not in PATH, we are inside the container (or in an
# environment without docker) -> call rocm-smi directly.
# On any error (docker fails, rocm-smi fails, data missing, parse failure) -> BLOCKED (return 1).
check_gpu() {
  local min_free="${1:-12}"
  local ok=1
  local out rc
  # Detect the environment: if docker is NOT available, we are inside the container.
  if command -v docker > /dev/null 2>&1; then
    # Host environment: use docker exec.
    if [ -z "${LLM_CONTAINER:-}" ]; then
      log "  ERROR: LLM_CONTAINER not set (required for docker exec) — BLOCKED"
      return 1
    fi
    out=$(docker exec "$LLM_CONTAINER" bash -lc "rocm-smi --showmeminfo vram" 2>&1)
    rc=$?
    if [ $rc -ne 0 ]; then
      log "  ERROR: docker exec failed (exit code $rc) — BLOCKED"
      log "  Output: $out"
      return 1
    fi
  else
    # Container environment: call rocm-smi directly.
    if ! command -v rocm-smi > /dev/null 2>&1; then
      log "  ERROR: rocm-smi not found in PATH (and docker is not available) — BLOCKED"
      return 1
    fi
    out=$(rocm-smi --showmeminfo vram 2>&1)
    rc=$?
    if [ $rc -ne 0 ]; then
      log "  ERROR: rocm-smi failed (exit code $rc) — BLOCKED"
      log "  Output: $out"
      return 1
    fi
  fi
  if [ -z "$out" ]; then
    log "  ERROR: rocm-smi returned no output (exit code $rc) — BLOCKED"
    return 1
  fi
  for gpu in 0 1; do
    local t u free
    # Parse the total and used VRAM for GPU[gpu] (grep -F matches the literal GPU id).
    t=$(echo "$out" | grep -F "GPU[${gpu}]" | grep "VRAM Total Memory" | awk '{print $NF}')
    u=$(echo "$out" | grep -F "GPU[${gpu}]" | grep "VRAM Total Used Memory" | awk '{print $NF}')
    if [ -n "$t" ] && [ -n "$u" ] && [[ "$t" =~ ^[0-9]+$ ]] && [[ "$u" =~ ^[0-9]+$ ]]; then
      free=$(( (t - u) / 1000000000 ))
      log "  GPU${gpu}: total=${t}B used=${u}B free=${free}GB (need >= ${min_free}GB)"
      if [ "$free" -lt "$min_free" ]; then
        ok=0
      fi
    else
      log "  GPU${gpu}: could not parse VRAM (t='$t' u='$u') — BLOCKED"
      log "  Raw output: $out"
      ok=0
    fi
  done
  return $(( 1 - ok ))
}

# Standard task wrapper: sets up logging, runs the task function, records status
run_task() {
  local task_name="$1"
  local task_dir="$2"
  local task_func="$3"
  TASK_NAME="$task_name"
  TASK_START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  local results_dir="experiment_results/${task_name}"
  mkdir -p "$results_dir"
  TASK_LOG="${results_dir}/run.log"
  TASK_STATUS="${results_dir}/status.txt"
  TASK_RESULT="${results_dir}/result.json"
  # Check if the task already passed (and code/config unchanged)
  if [ -f "$TASK_STATUS" ] && [ "$(cat "$TASK_STATUS")" = "PASS" ]; then
    log "Task ${task_name} already PASSED — skipping (re-run with --force to override)"
    return 0
  fi
  # Archive old results before re-running (so old results are preserved)
  if [ -f "$TASK_STATUS" ] && [ "$(cat "$TASK_STATUS")" != "PASS" ]; then
    local archive_dir="${results_dir}/archive_$(date -u +%Y%m%d_%H%M%S)"
    mkdir -p "$archive_dir"
    for f in run.log result.json result.csv status.txt; do
      [ -f "${results_dir}/${f}" ] && cp "${results_dir}/${f}" "$archive_dir/"
    done
    log "Archived old results to ${archive_dir}/"
  fi
  # Write a "RUNNING" status at the start (so an interrupted task is marked as RUNNING)
  echo "RUNNING" > "$TASK_STATUS"
  log "=== ${task_name} START ==="
  if "$task_func"; then
    status "PASS"
    write_result "PASS" ""
    return 0
  else
    local rc=$?
    status "FAIL"
    write_result "FAIL" "\"exit_code\": ${rc}"
    return $rc
  fi
}
