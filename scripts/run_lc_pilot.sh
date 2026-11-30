#!/usr/bin/env bash
# =============================================================================
# LONG-CONTEXT PILOT — STANDALONE GPU HANDOFF WRAPPER
#
# Run EXACTLY ONE command (after stopping LLM Radiance to free the GPUs):
#   docker exec -it dutai-llm bash -lc "cd /workspace && bash scripts/run_lc_pilot.sh"
#
# This script is SELF-CONTAINED: it does NOT depend on any LLM/Goal-mode
# session. It:
#   1. Checks GPU VRAM (both GPUs) + host RAM; ABORTS if insufficient.
#   2. Runs the 100-step pilot (config/dense_129m_lc4096_pilot.yaml, resume
#      from checkpoints/dense_129m_best.pt, RoPE base-scaling 2x, seq_len 4096).
#   3. Logs everything to logs/lc_pilot_run.log.
#   4. Records the exit code and writes a clear DONE/FAILED marker.
#   5. Does NOT run any other task. Does NOT overwrite official checkpoints
#      (pilot uses the separate prefix dense_129m_lc4096_pilot).
#
# After it finishes, STOP. Do not start the 15,000-step fine-tune.
# Restart LLM Radiance and return to the Goal-mode session with the log.
# =============================================================================
set -uo pipefail   # NOT -e: we want to capture the exit code, not abort early

cd /workspace
LOG=logs/lc_pilot_run.log
SUMMARY=logs/lc_pilot_summary.json
RESULT=logs/lc_pilot_result.txt
mkdir -p logs

# ---- 0. PREFLIGHT (BEFORE opening the log) -------------------------------
# Check ALL pilot output paths BEFORE opening the run log (tee would truncate
# an existing log) or writing the result marker. If any output path already
# exists, lc_pilot.py --preflight prints to the terminal and exits 4; we then
# exit 4 WITHOUT opening the log or writing any file (no old log/marker is
# clobbered). Only when ALL output paths are absent do we open the log and
# proceed to the resource gate.

# Enable the memory-efficient SDPA backend on ROCm/gfx1200. Without this flag,
# the EFFICIENT/FLASH SDPA backends are unavailable ("No available kernel"), and
# SDPA silently falls back to the MATH backend (which materializes the full
# attention matrix and OOMs at seq_len=4096). With this flag, the EFFICIENT
# backend is available (tiled approach, no attention matrix). This does NOT
# change the experiment (same model, seq_len, batch, precision).
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

# Reduce CUDA memory fragmentation (a safe fallback; the EFFICIENT backend is
# the real fix). NOTE: expandable_segments:True made it WORSE (over-reserves
# VA: 14.85 GiB allocated vs 13.51 GiB with the default allocator). Instead, cap
# the max split size to reduce fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

python3 scripts/lc_pilot.py --preflight
PF=$?
if [ "$PF" -ne 0 ]; then
  # preflight already printed the collision details to the terminal.
  echo "RESULT: preflight failed (exit $PF) — no log opened, no files written."
  exit "$PF"
fi

# ---- open the run log ONLY after the preflight passes --------------------
exec > >(tee "$LOG") 2>&1

echo "=============================================================="
echo "LC PILOT START: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "=============================================================="

# ---- 1. resource gate (rocm-smi sees both GPUs) --------------------------
echo "--- GPU VRAM check (rocm-smi) ---"
rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\[0\]|GPU\[1\]' | sed 's/^/  /' || true

# free VRAM (bytes) on GPU0 and GPU1 — parse total and used SEPARATELY
# (rocm-smi labels: "VRAM Total Memory" and "VRAM Total Used Memory")
T0=$(rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\[0\]' | grep 'VRAM Total Memory' | awk '{print $NF}')
U0=$(rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\[0\]' | grep 'VRAM Total Used Memory' | awk '{print $NF}')
T1=$(rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\[1\]' | grep 'VRAM Total Memory' | awk '{print $NF}')
U1=$(rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\[1\]' | grep 'VRAM Total Used Memory' | awk '{print $NF}')

# SAFETY: if VRAM could not be read/parsed (empty or non-numeric), ABORT —
# never proceed when resources cannot be verified.
is_num() { [[ "$1" =~ ^[0-9]+$ ]]; }
if ! is_num "$T0" || ! is_num "$U0" || ! is_num "$T1" || ! is_num "$U1"; then
  echo "ABORT: could not read/parse GPU VRAM (T0='$T0' U0='$U0' T1='$T1' U1='$U1')."
  echo "RESULT=ABORT (VRAM parse failure — resources unverified)" | tee "$RESULT"
  exit 3
fi
FREE0=$(( (T0 - U0) / 1000000000 ))
FREE1=$(( (T1 - U1) / 1000000000 ))
echo "  free VRAM: GPU0=${FREE0}GB GPU1=${FREE1}GB (need >= 12GB on GPU0)"

# host RAM available (GB)
AVAIL_RAM=$(free -g | awk '/^Mem:/{print $7}')
if ! is_num "$AVAIL_RAM"; then
  echo "ABORT: could not read/parse host RAM (AVAIL_RAM='$AVAIL_RAM')."
  echo "RESULT=ABORT (RAM parse failure — resources unverified)" | tee "$RESULT"
  exit 3
fi
echo "  host RAM available: ${AVAIL_RAM}GB (need >= 4GB)"

if [ "${FREE0:-0}" -lt 12 ]; then
  echo "ABORT: insufficient free VRAM on GPU0 (${FREE0}GB < 12GB). Not running."
  echo "RESULT=ABORT (insufficient VRAM)" | tee "$RESULT"
  exit 2
fi
if [ "${AVAIL_RAM:-0}" -lt 4 ]; then
  echo "ABORT: insufficient host RAM (${AVAIL_RAM}GB < 4GB). Not running."
  echo "RESULT=ABORT (insufficient RAM)" | tee "$RESULT"
  exit 2
fi
echo "resource gate: PASS"
echo ""

# ---- 2. run the pilot ----------------------------------------------------
echo "--- running 100-step pilot (this is the long part) ---"
python3 scripts/lc_pilot.py
RC=$?
echo ""

# ---- 3. post-run GPU state ----------------------------------------------
echo "--- post-run GPU VRAM (rocm-smi) ---"
rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\[0\]|GPU\[1\]' | sed 's/^/  /' || true

# ---- 4. result marker ----------------------------------------------------
echo "=============================================================="
if [ "$RC" -eq 0 ] && [ -f "$SUMMARY" ]; then
  echo "PILOT DONE (exit 0). Summary in $SUMMARY:"
  cat "$SUMMARY"
  echo "RESULT=DONE (exit 0)" | tee "$RESULT"
  echo "NEXT: stop, restart LLM Radiance, return to Goal-mode with $LOG"
  echo "DO NOT start the 15,000-step fine-tune."
elif [ "$RC" -eq 4 ]; then
  echo "PILOT ABORTED (exit 4: preflight collision — an output path already existed)."
  echo "Nothing was run or overwritten. Remove the listed files manually to re-run."
  echo "RESULT=ABORT (exit 4: preflight collision)" | tee "$RESULT"
else
  echo "PILOT FAILED (exit $RC). See $LOG for details."
  echo "RESULT=FAILED (exit $RC)" | tee "$RESULT"
fi
echo "END: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "=============================================================="
exit "$RC"
