#!/usr/bin/env bash
# =============================================================================
# LC VERIFICATION — HOST-SIDE SCRIPT (SIMPLIFIED)
#
# Run EXACTLY ONE command on the Ubuntu host:
#   bash scripts/run_lc_verification.sh
#
# YOU manage Radiance: stop it BEFORE running this script, start it back
# AFTER the script finishes. This script does NOT stop/start/restart/check
# the Radiance container (or any other container).
#
# What this script does:
#   A. Preflight: Docker daemon, dutai-llm running, GPU free VRAM (>= 12GB
#      on EACH GPU). If insufficient, stops immediately (does NOT free the
#      GPU or touch any other process).
#   B. C1: SDPA backend verification (inside dutai-llm).
#   C. C2: Full-model memory verification (inside dutai-llm).
#   D. Report to reports/lc_verification_<timestamp>.log (PASS/FAIL per item).
#
# Safety:
#   - Does NOT stop/start/restart any container.
#   - Does NOT run the 100-step pilot or full training.
#   - Does NOT overwrite checkpoints or old logs.
# =============================================================================
set -uo pipefail   # NOT -e: we want to capture the exit code, not abort early

LLM_CONTAINER="dutai-llm"
TIMESTAMP=$(date -u +%Y%m%d_%H%M%S)
REPORT="reports/lc_verification_${TIMESTAMP}.log"
mkdir -p reports

# ---- A. Preflight ----------------------------------------------------------
echo "=== A. PREFLIGHT ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ===" | tee -a "$REPORT"

# A1: Docker daemon
if ! docker info > /dev/null 2>&1; then
  echo "PREFLIGHT FAIL: Docker daemon not reachable." | tee -a "$REPORT"
  echo "RESULT=BLOCKED (Docker daemon not reachable)" | tee -a "$REPORT"
  exit 3
fi
echo "Docker daemon: OK" | tee -a "$REPORT"

# A2: dutai-llm running
LLM_STATUS=$(docker inspect -f '{{.State.Running}}' "$LLM_CONTAINER" 2>/dev/null || echo "missing")
if [ "$LLM_STATUS" != "true" ]; then
  echo "PREFLIGHT FAIL: $LLM_CONTAINER is not running (status: $LLM_STATUS)." | tee -a "$REPORT"
  echo "RESULT=BLOCKED ($LLM_CONTAINER not running)" | tee -a "$REPORT"
  exit 3
fi
echo "$LLM_CONTAINER: running" | tee -a "$REPORT"

# A3: GPU free VRAM (need >= 12GB on EACH GPU)
echo "" | tee -a "$REPORT"
echo "GPU free VRAM check (need >= 12GB on each GPU):" | tee -a "$REPORT"
docker exec "$LLM_CONTAINER" bash -lc "rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\[0\]|GPU\[1\]'" 2>/dev/null | sed 's/^/  /' | tee -a "$REPORT"
for GPU in 0 1; do
  T=$(docker exec "$LLM_CONTAINER" bash -lc "rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\[${GPU}\]' | grep 'VRAM Total Memory' | awk '{print \$NF}'" 2>/dev/null)
  U=$(docker exec "$LLM_CONTAINER" bash -lc "rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\[${GPU}\]' | grep 'VRAM Total Used Memory' | awk '{print \$NF}'" 2>/dev/null)
  if [ -n "$T" ] && [ -n "$U" ] && [[ "$T" =~ ^[0-9]+$ ]] && [[ "$U" =~ ^[0-9]+$ ]]; then
    FREE=$(( (T - U) / 1000000000 ))
    echo "  GPU${GPU}: free ${FREE}GB" | tee -a "$REPORT"
    if [ "$FREE" -lt 12 ]; then
      echo "BLOCKED: GPU${GPU} free VRAM ${FREE}GB < 12GB. Stopping immediately (NOT freeing the GPU, NOT touching any process)." | tee -a "$REPORT"
      echo "RESULT=BLOCKED (insufficient GPU VRAM)" | tee -a "$REPORT"
      exit 3
    fi
  else
    echo "BLOCKED: could not parse GPU${GPU} VRAM (T='$T' U='$U'). Stopping." | tee -a "$REPORT"
    echo "RESULT=BLOCKED (VRAM parse failure)" | tee -a "$REPORT"
    exit 3
  fi
done
echo "Preflight: PASS" | tee -a "$REPORT"

# ---- B. C1: SDPA backend verification ---------------------------------------
echo "" | tee -a "$REPORT"
echo "=== B. C1: SDPA BACKEND VERIFICATION ===" | tee -a "$REPORT"
docker exec "$LLM_CONTAINER" bash -lc "cd /workspace && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python3 scripts/verify_sdpa_backend.py" 2>&1 | tee -a "$REPORT"
SDPA_RC=$?
echo "C1 exit code: $SDPA_RC" | tee -a "$REPORT"

# ---- C. C2: Full-model memory verification ---------------------------------
echo "" | tee -a "$REPORT"
echo "=== C. C2: FULL-MODEL MEMORY VERIFICATION ===" | tee -a "$REPORT"
docker exec "$LLM_CONTAINER" bash -lc "cd /workspace && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python3 scripts/verify_full_model_memory.py" 2>&1 | tee -a "$REPORT"
MEM_RC=$?
echo "C2 exit code: $MEM_RC" | tee -a "$REPORT"

# ---- D. Report summary -----------------------------------------------------
echo "" | tee -a "$REPORT"
echo "=== D. REPORT SUMMARY ===" | tee -a "$REPORT"
echo "Preflight: PASS" | tee -a "$REPORT"
echo "C1 (SDPA backend): $([ $SDPA_RC -eq 0 ] && echo 'PASS' || echo "FAIL (exit $SDPA_RC)")" | tee -a "$REPORT"
echo "C2 (full-model memory): $([ $MEM_RC -eq 0 ] && echo 'PASS' || echo "FAIL (exit $MEM_RC)")" | tee -a "$REPORT"
if [ $SDPA_RC -eq 0 ] && [ $MEM_RC -eq 0 ]; then
  echo "OVERALL: PASS" | tee -a "$REPORT"
  echo "Report: $REPORT" | tee -a "$REPORT"
  exit 0
else
  echo "OVERALL: FAIL" | tee -a "$REPORT"
  echo "Report: $REPORT" | tee -a "$REPORT"
  exit 1
fi
