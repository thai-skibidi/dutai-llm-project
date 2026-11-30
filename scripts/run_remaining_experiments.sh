#!/usr/bin/env bash
# DUTAI LLM — Run all remaining experiments in a single command.
#
# Usage:
#   cd /workspace
#   bash scripts/run_remaining_experiments.sh
#
# Phases (run sequentially):
#   1. Preflight (GPU, RAM, disk, checkpoints, dataset, tokenizer)
#   2. SFT smoke test (full, on GPU)
#   3. SFT training (100 optimizer steps)
#   4. SFT evaluation (4 diagnostic cases)
#   5. Long-context benchmark
#   6. LC4096 INT8 quantization and evaluation
#   7. Post-evaluation
#   8. Report data collection
#
# Rules:
#   - Run sequentially (no parallel GPU workloads).
#   - Do NOT start the next phase if the previous phase FAILs.
#   - Do NOT kill or stop any process.
#   - Do NOT stop Radiance/LLM.
#   - Each phase has its own log and status (PASS/FAIL/NOT RUN).
#   - Do NOT overwrite old logs/results.
#   - Resume and skip: phases that are already PASS with valid output are skipped.
#   - Do NOT re-train SFT if the SFT checkpoint is confirmed complete.
set -uo pipefail

cd /workspace

# ---- 0. Create a new run directory with a timestamp ----
RUN_DIR="logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
WORKFLOW_LOG="$RUN_DIR/workflow.log"
STATUS_FILE="$RUN_DIR/status.json"

log() {
    echo "$1" | tee -a "$WORKFLOW_LOG"
}

set_status() {
    # $1 = phase name, $2 = status (PASS/FAIL/NOT RUN)
    python3 -c "
import json, os
status_file = '$STATUS_FILE'
data = {}
if os.path.exists(status_file):
    with open(status_file) as f:
        data = json.load(f)
data['$1'] = '$2'
with open(status_file, 'w') as f:
    json.dump(data, f, indent=2)
"
}

log "=== DUTAI LLM — Remaining Experiments Workflow ==="
log "Run directory: $RUN_DIR"
log ""

# ---- 1. Preflight ----
log "=== Phase 1: Preflight ==="
PREFLIGHT_PASS=1

# Check GPU0 and GPU1 VRAM
log "  Checking GPU VRAM..."
ROCMSMI_OUT=$(rocm-smi --showmeminfo vram 2>/dev/null)
if [ -z "$ROCMSMI_OUT" ]; then
    log "  FAIL: could not read GPU VRAM from rocm-smi (UNKNOWN)"
    PREFLIGHT_PASS=0
else
    for GPU_IDX in 0 1; do
        VRAM_TOTAL_LINE=$(echo "$ROCMSMI_OUT" | grep "GPU\[$GPU_IDX\]" | grep 'VRAM Total Memory (B):' | head -1)
        VRAM_USED_LINE=$(echo "$ROCMSMI_OUT" | grep "GPU\[$GPU_IDX\]" | grep 'VRAM Total Used Memory (B):' | head -1)
        if [ -z "$VRAM_TOTAL_LINE" ] || [ -z "$VRAM_USED_LINE" ]; then
            log "  FAIL: could not parse GPU$GPU_IDX VRAM lines (UNKNOWN)"
            PREFLIGHT_PASS=0
            continue
        fi
        VRAM_TOTAL_BYTES=$(echo "$VRAM_TOTAL_LINE" | grep -oP '(?<=\(B\): )\d+' | head -1)
        VRAM_USED_BYTES=$(echo "$VRAM_USED_LINE" | grep -oP '(?<=\(B\): )\d+' | head -1)
        if ! [[ "$VRAM_TOTAL_BYTES" =~ ^[0-9]+$ ]] || ! [[ "$VRAM_USED_BYTES" =~ ^[0-9]+$ ]]; then
            log "  FAIL: GPU$GPU_IDX VRAM values are not valid integers (UNKNOWN)"
            PREFLIGHT_PASS=0
            continue
        fi
        VRAM_TOTAL_GB=$(( VRAM_TOTAL_BYTES / 1073741824 ))
        VRAM_USED_GB=$(( VRAM_USED_BYTES / 1073741824 ))
        VRAM_FREE_GB=$(( (VRAM_TOTAL_BYTES - VRAM_USED_BYTES) / 1073741824 ))
        log "  GPU$GPU_IDX: Total = ${VRAM_TOTAL_GB} GiB, Used = ${VRAM_USED_GB} GiB, Free = ${VRAM_FREE_GB} GiB"
        if [ "$GPU_IDX" -eq 0 ] && [ "$VRAM_FREE_GB" -lt 4 ]; then
            log "  FAIL: GPU0 has insufficient VRAM (${VRAM_FREE_GB} GiB < 4 GiB)"
            PREFLIGHT_PASS=0
        fi
    done
fi

# Check RAM
log "  Checking RAM..."
RAM_AVAILABLE_GB=$(free -g | awk '/^Mem:/{print $7}')
if [ -z "$RAM_AVAILABLE_GB" ] || [ "$RAM_AVAILABLE_GB" -lt 4 ]; then
    log "  FAIL: RAM insufficient (${RAM_AVAILABLE_GB:-UNKNOWN} GB < 4 GB)"
    PREFLIGHT_PASS=0
else
    log "  RAM available: ${RAM_AVAILABLE_GB} GB"
fi

# Check disk (POSIX-compatible: df -Pk, parse in KB, convert to GB numerically)
log "  Checking disk..."
DISK_AVAILABLE_KB=$(df -Pk /workspace | awk 'NR==2{print $4}')
if ! [[ "$DISK_AVAILABLE_KB" =~ ^[0-9]+$ ]]; then
    log "  FAIL: could not parse disk space from df (UNKNOWN)"
    PREFLIGHT_PASS=0
else
    DISK_AVAILABLE_GB=$(( DISK_AVAILABLE_KB / 1048576 ))
    if [ "$DISK_AVAILABLE_GB" -lt 10 ]; then
        log "  FAIL: disk insufficient (${DISK_AVAILABLE_GB} GB < 10 GB)"
        PREFLIGHT_PASS=0
    else
        log "  Disk available: ${DISK_AVAILABLE_GB} GB"
    fi
fi

# Check checkpoints
log "  Checking checkpoints..."
for CKPT in "checkpoints/dense_129m_lc4096_final.pt" "checkpoints/dense_129m_best.pt" "checkpoints/dense_129m_best_int8.pt"; do
    if [ ! -f "$CKPT" ]; then
        log "  FAIL: checkpoint not found: $CKPT"
        PREFLIGHT_PASS=0
    else
        log "  $CKPT (exists)"
    fi
done

# Check dataset and tokenizer
log "  Checking dataset and tokenizer..."
for FILE in "data/sft/sft_train.bin" "data/sft/sft_train_meta.json" "data/tokenizer/tokenizer.json" "data/corpus/val.txt"; do
    if [ ! -f "$FILE" ]; then
        log "  FAIL: file not found: $FILE"
        PREFLIGHT_PASS=0
    else
        log "  $FILE (exists)"
    fi
done

if [ "$PREFLIGHT_PASS" -eq 1 ]; then
    log "  Preflight: PASS"
    set_status "preflight" "PASS"
else
    log "  Preflight: FAIL"
    set_status "preflight" "FAIL"
    log ""
    log "=== WORKFLOW ABORTED (preflight FAIL) ==="
    log "Free the GPU and re-run the workflow."
    exit 1
fi
log ""

# ---- 2. SFT smoke test (full, on GPU) ----
log "=== Phase 2: SFT Smoke Test ==="
if [ -f "$RUN_DIR/sft_smoke_test.log" ] && grep -q "RESULT: PASS" "$RUN_DIR/sft_smoke_test.log" 2>/dev/null; then
    log "  SKIP (already PASS)"
    set_status "sft_smoke_test" "PASS"
else
    # Check if the SFT checkpoint already exists and is valid
    if [ -f "checkpoints/dense_129m_lc4096_sft_final.pt" ]; then
        log "  SFT checkpoint exists: checkpoints/dense_129m_lc4096_sft_final.pt"
        log "  (will still run the smoke test to verify the pipeline)"
    fi
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
    python3 scripts/sft_smoke_test.py 2>&1 | tee "$RUN_DIR/sft_smoke_test.log"
    RC=${PIPESTATUS[0]}
    if [ $RC -eq 0 ] && grep -q "RESULT: PASS" "$RUN_DIR/sft_smoke_test.log"; then
        log "  Smoke test: PASS"
        set_status "sft_smoke_test" "PASS"
    else
        log "  Smoke test: FAIL (exit $RC)"
        set_status "sft_smoke_test" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (smoke test FAIL) ==="
        exit 1
    fi
fi
log ""

# ---- 3. SFT training ----
log "=== Phase 3: SFT Training ==="
SFT_CKPT="checkpoints/dense_129m_lc4096_sft_final.pt"
SFT_LOG="logs/dense_129m_lc4096_sft.jsonl"
if [ -f "$SFT_CKPT" ] && [ -f "$SFT_LOG" ] && grep -q "training finished" "$SFT_LOG" 2>/dev/null; then
    log "  SKIP (SFT checkpoint exists and training log shows completion)"
    set_status "sft_training" "PASS"
elif [ -f "$SFT_CKPT" ]; then
    log "  SFT checkpoint exists but training log does not show completion"
    log "  NOT overwriting. Please verify the checkpoint manually."
    log "  (If the checkpoint is valid, create a marker file: touch $RUN_DIR/sft_training_done)"
    if [ -f "$RUN_DIR/sft_training_done" ]; then
        log "  Marker file found — treating as PASS"
        set_status "sft_training" "PASS"
    else
        log "  SFT training: NOT RUN (checkpoint exists but not confirmed)"
        set_status "sft_training" "NOT RUN"
        log ""
        log "=== WORKFLOW ABORTED (SFT training NOT RUN) ==="
        exit 1
    fi
else
    log "  Running SFT training (100 optimizer steps)..."
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
    python3 src/train.py --config config/dense_129m_lc4096_sft.yaml 2>&1 | tee "$RUN_DIR/sft_training.log"
    RC=${PIPESTATUS[0]}
    if [ $RC -eq 0 ] && [ -f "$SFT_CKPT" ]; then
        log "  SFT training: PASS"
        set_status "sft_training" "PASS"
    else
        log "  SFT training: FAIL (exit $RC)"
        set_status "sft_training" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (SFT training FAIL) ==="
        exit 1
    fi
fi
log ""

# ---- 4. SFT evaluation ----
log "=== Phase 4: SFT Evaluation ==="
SFT_EVAL_LOG="$RUN_DIR/sft_evaluation.log"
if [ -f "$SFT_EVAL_LOG" ] && grep -q "=== Done ===" "$SFT_EVAL_LOG" 2>/dev/null; then
    log "  SKIP (already completed)"
    set_status "sft_evaluation" "PASS"
else
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
    python3 scripts/niah_diagnostic_test.py \
        --checkpoint "$SFT_CKPT" 2>&1 | tee "$SFT_EVAL_LOG"
    RC=${PIPESTATUS[0]}
    if [ $RC -eq 0 ]; then
        log "  SFT evaluation: PASS"
        set_status "sft_evaluation" "PASS"
    else
        log "  SFT evaluation: FAIL (exit $RC)"
        set_status "sft_evaluation" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (SFT evaluation FAIL) ==="
        exit 1
    fi
fi
log ""

# ---- 5. Long-context benchmark ----
log "=== Phase 5: Long-context Benchmark ==="
LC_LOG="$RUN_DIR/long_context.log"
# Persistent, safe skip logic: skip only if the existing result belongs to the
# expected LC4096 checkpoint and contains valid metrics (ppl_4096 > 0,
# throughput_4096 > 0). Do NOT trust a marker file alone.
LC_SKIP=$(python3 -c "
import json, os, math
try:
    with open('experiment_results/long_context/result.json') as f:
        data = json.load(f)
    # Check the checkpoint
    ckpt = data.get('checkpoint', data.get('ckpt', ''))
    if 'dense_129m_lc4096_final' not in str(ckpt):
        print('WRONG_CKPT')
        exit()
    # Check the metrics
    ppl = data.get('ppl_4096')
    tp = data.get('throughput_4096')
    def valid(v):
        if v is None or isinstance(v, str):
            return False
        if isinstance(v, float):
            return math.isfinite(v) and v > 0
        if isinstance(v, int):
            return v > 0
        return False
    if not valid(ppl) or not valid(tp):
        print('INVALID_METRICS')
        exit()
    # Check the status if provided
    status = data.get('status', None)
    if status not in (None, 'PASS'):
        print('FAIL_STATUS')
        exit()
    print('VALID')
except Exception:
    print('MISSING_OR_MALFORMED')
" 2>/dev/null)
if [ "$LC_SKIP" = "VALID" ]; then
    log "  SKIP (existing result is valid for the LC4096 checkpoint)"
    set_status "long_context" "PASS"
else
    log "  Long-context result status: ${LC_SKIP:-MISSING} (will re-run)"
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
    python3 experiments/04_long_context/eval_long_context.py 2>&1 | tee "$LC_LOG"
    RC=${PIPESTATUS[0]}
    if [ $RC -eq 0 ]; then
        log "  Long-context benchmark: PASS"
        set_status "long_context" "PASS"
    else
        log "  Long-context benchmark: FAIL (exit $RC)"
        set_status "long_context" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (long-context benchmark FAIL) ==="
        exit 1
    fi
fi
log ""

# ---- 6. LC4096 INT8 quantization and evaluation ----
log "=== Phase 6: LC4096 INT8 ==="
INT8_CKPT="checkpoints/dense_129m_lc4096_final_int8.pt"
INT8_LOG="$RUN_DIR/int8.log"
if [ -f "$INT8_CKPT" ] && [ -f "experiment_results/int8/result.json" ] && grep -q "lc4096_int8_dequant" "experiment_results/int8/result.json" 2>/dev/null; then
    log "  SKIP (LC4096 INT8 checkpoint and evaluation already exist)"
    set_status "int8_lc4096" "PASS"
else
    log "  Quantizing dense_129m_lc4096_final.pt -> $INT8_CKPT ..."
    python3 -c '
import sys; sys.path.insert(0, ".")
from src.quant.quantize import quantize_checkpoint
result = quantize_checkpoint("checkpoints/dense_129m_lc4096_final.pt", "checkpoints/dense_129m_lc4096_final_int8.pt")
print(f"  Quantization complete: {result}")
' 2>&1 | tee -a "$INT8_LOG"
    RC=${PIPESTATUS[0]}
    if [ $RC -ne 0 ]; then
        log "  INT8 quantization: FAIL (exit $RC)"
        set_status "int8_lc4096" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (INT8 quantization FAIL) ==="
        exit 1
    fi
    log "  Running INT8 evaluation..."
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
    python3 experiments/02_int8/eval_int8.py 2>&1 | tee -a "$INT8_LOG"
    RC=${PIPESTATUS[0]}
    if [ $RC -eq 0 ]; then
        log "  INT8 evaluation: PASS"
        set_status "int8_lc4096" "PASS"
    else
        log "  INT8 evaluation: FAIL (exit $RC)"
        set_status "int8_lc4096" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (INT8 evaluation FAIL) ==="
        exit 1
    fi
fi
log ""

# ---- 7. Post-evaluation ----
log "=== Phase 7: Post-evaluation ==="
POST_LOG="$RUN_DIR/post_eval.log"
# Skip only if the existing result JSON explicitly reports PASS
POST_STATUS=$(python3 -c "
import json, os
try:
    with open('experiment_results/post_eval/result.json') as f:
        data = json.load(f)
    print(data.get('status', 'MISSING'))
except Exception:
    print('MISSING')
" 2>/dev/null)
if [ "$POST_STATUS" = "PASS" ]; then
    log "  SKIP (post-evaluation result explicitly reports PASS)"
    set_status "post_eval" "PASS"
else
    log "  Post-evaluation status: ${POST_STATUS:-MISSING} (will re-run)"
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
    python3 experiments/06_post_eval/eval_post.py 2>&1 | tee "$POST_LOG"
    RC=${PIPESTATUS[0]}
    if [ $RC -eq 0 ]; then
        log "  Post-evaluation: PASS"
        set_status "post_eval" "PASS"
    else
        log "  Post-evaluation: FAIL (exit $RC)"
        set_status "post_eval" "FAIL"
        log ""
        log "=== WORKFLOW ABORTED (post-evaluation FAIL) ==="
        exit 1
    fi
fi
log ""

# ---- 8. Report data collection ----
log "=== Phase 8: Report Data Collection ==="
REPORT_DIR="reports/experiment_summary"
mkdir -p "$REPORT_DIR"
python3 scripts/collect_experiment_summary.py 2>&1 | tee "$RUN_DIR/report.log"
RC=${PIPESTATUS[0]}
if [ $RC -eq 0 ]; then
    log "  Report data collection: PASS"
    set_status "report" "PASS"
else
    log "  Report data collection: FAIL (exit $RC)"
    set_status "report" "FAIL"
fi
log ""

# ---- Final summary ----
log "=== WORKFLOW COMPLETE ==="
log "Run directory: $RUN_DIR"
log "Status file: $STATUS_FILE"
log "Report: $REPORT_DIR/"
cat "$STATUS_FILE" 2>/dev/null | tee -a "$WORKFLOW_LOG"
exit 0
