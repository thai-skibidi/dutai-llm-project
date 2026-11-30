#!/usr/bin/env bash
# ============================================================
# STANDALONE PILOT RUNNER — no LLM agent required.
#
# SAFETY GUARANTEES:
#   - NEVER runs official training (never calls src/train.py)
#   - NEVER deletes data, checkpoints or containers
#   - Aborts BEFORE running if free VRAM < threshold (OOM prevention)
#   - Each step's OOM/NaN/Inf is recorded in the JSON/JSONL/MD reports
#
# SEQUENCE:
#   0. GPU detection (scripts/gpu_check.py)
#   1. VRAM safety pre-check (abort if < MIN_FREE_VRAM_GB)
#   2. Smoke test
#   3. Warmup 100 steps
#   4. Benchmark 300 steps FP32
#   5. Benchmark 300 steps BF16
#   6. Soak 45 minutes
#   7. Markdown report (scripts/make_pilot_report.py)
#
# USAGE:
#   ./scripts/run_pilot_full.sh            # dense (default)
#   ./scripts/run_pilot_full.sh moe4
#
# OUTPUT: results/benchmark/  (JSON + JSONL + REPORT.md + orchestrator log)
# ============================================================
set -uo pipefail
cd "$(dirname "$0")/.."

CFG=${1:-dense}
OUT=results/benchmark
MIN_FREE_VRAM_GB=8
SOAK_MINUTES=45
mkdir -p "$OUT"
TS=$(date +%Y%m%d_%H%M%S)
ORCH="$OUT/orchestrator_${CFG}_${TS}.log"

# tee all output to the orchestrator log
exec > >(tee -a "$ORCH") 2>&1

echo "============================================================"
echo "PILOT START  $(date)  config=$CFG"
echo "container: dutai-llm | output: $OUT"
echo "============================================================"

# --- 0. container alive? ---
if ! docker ps --format '{{.Names}}' | grep -q '^dutai-llm$'; then
  echo "ERROR: container dutai-llm is not running. Start it:  docker start dutai-llm"
  exit 1
fi

# --- 0b. GPU detection ---
echo ""
echo "=== STEP 0: GPU detection ==="
docker exec dutai-llm bash -c "cd /workspace && python3 scripts/gpu_check.py"
rc=$?
if [ $rc -ne 0 ]; then
  echo "ABORT: GPU check FAILED (see $OUT/gpu_check.json)"
  exit 1
fi

# --- 1. VRAM safety pre-check ---
echo ""
echo "=== STEP 1: VRAM safety pre-check (threshold ${MIN_FREE_VRAM_GB} GB) ==="
FREE=$(docker exec dutai-llm python3 -c "
import torch
f0 = torch.cuda.mem_get_info(0)[0]
f1 = torch.cuda.mem_get_info(1)[0]
print(min(f0, f1) / 1e9)
")
echo "min free VRAM (GPU0, GPU1): ${FREE} GB"
if python3 -c "exit(0 if float('$FREE') >= $MIN_FREE_VRAM_GB else 1)"; then
  echo "VRAM OK — proceeding"
else
  echo "ABORT: free VRAM ${FREE} GB < ${MIN_FREE_VRAM_GB} GB."
  echo "       A process is occupying the GPUs (e.g. radiance)."
  echo "       Stop it first (docker stop <name>), then re-run this script."
  exit 1
fi

# helper: run one pilot step, record exit code, continue on failure (except smoke/warmup)
run_step() {
  local name=$1; shift
  echo ""
  echo "=== STEP: $name  $(date) ==="
  docker exec dutai-llm bash -c "cd /workspace && $*"
  local rc=$?
  echo "STEP $name exit=$rc  $(date)"
  return $rc
}

# --- 2. smoke ---
run_step "smoke" "python3 src/pilot.py --config config/$CFG.yaml --mode smoke" || {
  echo "ABORT: smoke test FAILED — do not continue (see $OUT/pilot_${CFG}_smoke_*.json)"
  exit 1
}

# --- 3. warmup ---
run_step "warmup" "python3 src/pilot.py --config config/$CFG.yaml --mode warmup --steps 100" || {
  echo "ABORT: warmup FAILED (see $OUT/pilot_${CFG}_warmup_*.json)"
  exit 1
}

# --- 4. benchmark FP32 ---
run_step "benchmark_fp32" "python3 src/pilot.py --config config/$CFG.yaml --mode benchmark --steps 300 --precision fp32" || \
  echo "WARN: benchmark fp32 FAILED/OOM (cause recorded in report) — continuing to bf16"

# --- 5. benchmark BF16 ---
run_step "benchmark_bf16" "python3 src/pilot.py --config config/$CFG.yaml --mode benchmark --steps 300 --precision bf16" || \
  echo "WARN: benchmark bf16 FAILED/OOM (cause recorded in report)"

# --- 6. soak ---
run_step "soak" "python3 src/pilot.py --config config/$CFG.yaml --mode soak --minutes $SOAK_MINUTES" || \
  echo "WARN: soak FAILED/OOM (cause recorded in report)"

# --- 7. markdown report ---
echo ""
echo "=== STEP 7: Markdown report ==="
docker exec dutai-llm bash -c "cd /workspace && python3 scripts/make_pilot_report.py"

echo ""
echo "============================================================"
echo "PILOT DONE  $(date)"
echo "Reports: $OUT/"
echo "  - $OUT/REPORT.md            (summary)"
echo "  - $OUT/gpu_check.json"
echo "  - $OUT/pilot_${CFG}_*_*.json / .jsonl"
echo "  - $ORCH  (full log)"
echo "Check completion:  ls -la $OUT/ | grep $CFG  &&  cat $OUT/REPORT.md"
echo "============================================================"
