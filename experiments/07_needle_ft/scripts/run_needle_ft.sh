#!/usr/bin/env bash
# Needle-FT orchestration script — self-contained, single-GPU.
#
# Creates a unique run directory and runs:
#   1. CPU-only preflight (STOP if any check fails)
#   2. Dataset generation (450 train + 75 val + 150 test)
#   3. Needle-FT training (225 steps, BF16 + FP32 CE)
#   4. Track A: NIAH eval on base checkpoint (20 cases)
#   5. Track A: NIAH eval on fine-tuned checkpoint (20 cases)
#   6. Track B: held-out test on base checkpoint (150 cases)
#   7. Track B: held-out test on fine-tuned checkpoint (150 cases)
#   8. Aggregate the before/after comparison
#
# Overwrite protection:
#   - Refuses to run if the run directory already exists.
#   - All outputs go to the unique run directory.
#   - Never modifies any existing checkpoint, tokenizer, dataset, log, baseline, or result.
#
# Wall-clock watchdog: if elapsed > 4h30m, skip the remaining evaluation phases.
#
# Usage:
#   cd /workspace && bash experiments/07_needle_ft/scripts/run_needle_ft.sh
#
# Exit code: 0 = success, 1 = preflight fail, 2 = config error, 3 = timeout (PARTIAL)
set -uo pipefail

cd /workspace

# ---- 0. Wall-clock watchdog (T0 set at the START of the orchestration) ----
T0=$(date +%s)
WALL_CLOCK_LIMIT=$(( 4 * 3600 + 30 * 60 ))  # 4h30m from T0 (never reset)

elapsed() {
    echo $(( $(date +%s) - T0 ))
}

# ---- 0. Create a unique run directory ----
TS=$(date -u +%Y%m%d_%H%M%S)
RUN_DIR="experiments/07_needle_ft/runs/${TS}"
export NEEDLE_FT_RUN_DIR="$RUN_DIR"

echo "=== Needle-FT Orchestration ==="
echo "  Run directory: ${RUN_DIR}"

if [ -d "$RUN_DIR" ]; then
    echo "  [ERROR] Run directory already exists: ${RUN_DIR}"
    echo "  [ERROR] Refusing to run (overwrite protection)."
    exit 2
fi
mkdir -p "$RUN_DIR/data" "$RUN_DIR/checkpoints" "$RUN_DIR/results" "$RUN_DIR/logs"
echo "  Run directory created."

# ---- 1. CPU-only preflight ----
echo ""
echo "=== Phase 1: CPU-only preflight ==="
python3 experiments/07_needle_ft/scripts/preflight_check.py 2>&1 | tee "$RUN_DIR/logs/preflight.log"
RC=${PIPESTATUS[0]}
if [ $RC -ne 0 ]; then
    echo "  [FAIL] Preflight failed (exit $RC). Stopping."
    echo "STATUS: PREFLIGHT_FAIL" > "$RUN_DIR/status.txt"
    exit 1
fi
echo "  Preflight: PASS"

# ---- 2. Dataset generation ----
echo ""
echo "=== Phase 2: Dataset generation ==="
python3 experiments/07_needle_ft/scripts/generate_needle_data.py 2>&1 | tee "$RUN_DIR/logs/generate.log"
RC=${PIPESTATUS[0]}
if [ $RC -ne 0 ]; then
    echo "  [FAIL] Dataset generation failed (exit $RC). Stopping."
    echo "STATUS: GENERATE_FAIL" > "$RUN_DIR/status.txt"
    exit 1
fi
echo "  Dataset: generated"

# ---- 3. Re-run preflight (with the generated dataset) ----
echo ""
echo "=== Phase 3: Re-run preflight (with dataset) ==="
python3 experiments/07_needle_ft/scripts/preflight_check.py 2>&1 | tee -a "$RUN_DIR/logs/preflight.log"
RC=${PIPESTATUS[0]}
if [ $RC -ne 0 ]; then
    echo "  [FAIL] Preflight (with dataset) failed (exit $RC). Stopping."
    echo "STATUS: PREFLIGHT_FAIL" > "$RUN_DIR/status.txt"
    exit 1
fi
echo "  Preflight (with dataset): PASS"

# ---- 4. GPU preflight (check VRAM) ----
echo ""
echo "=== Phase 4: GPU preflight ==="
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
python3 -c "
import torch
if not torch.cuda.is_available():
    print('  [ERROR] CUDA is not available.')
    exit(2)
free, total = torch.cuda.mem_get_info()
print(f'  GPU: {torch.cuda.get_device_name(0)}')
print(f'  VRAM: {free/1e9:.2f} GB free / {total/1e9:.2f} GB total')
if free/1e9 < 4.0:
    print(f'  [ERROR] Insufficient VRAM ({free/1e9:.2f} GB < 4.0 GB).')
    exit(2)
print('  GPU preflight: PASS')
" 2>&1 | tee "$RUN_DIR/logs/gpu_preflight.log"
RC=${PIPESTATUS[0]}
if [ $RC -ne 0 ]; then
    echo "  [FAIL] GPU preflight failed (exit $RC). Stopping."
    echo "STATUS: GPU_PREFLIGHT_FAIL" > "$RUN_DIR/status.txt"
    exit 2
fi

# ---- 5. Training ----
echo ""
echo "=== Phase 5: Training (225 steps) ==="
CKPT="$RUN_DIR/checkpoints/needle_ft_20261129.pt"
# Wall-clock check before training (skip if the limit is already exceeded)
if [ $(elapsed) -gt $WALL_CLOCK_LIMIT ]; then
    echo "  [WALL-CLOCK] Elapsed > 4h30m before training. Skipping training."
    echo "STATUS: TIME_LIMIT" > "$RUN_DIR/status.txt"
    exit 3
fi
python3 experiments/07_needle_ft/scripts/train_needle_ft.py "$CKPT" 2>&1 | tee "$RUN_DIR/logs/train.log"
RC=${PIPESTATUS[0]}

# ---- Verify the training result (only allow evaluations if 225/225 steps completed) ----
TRAIN_OK=0
if [ $RC -eq 0 ]; then
    # Verify the checkpoint's step field == 225 (authoritative check)
    if [ -f "$CKPT" ]; then
        VERIFY=$(python3 -c "
import torch, sys
try:
    ck = torch.load('$CKPT', map_location='cpu', weights_only=False)
    step = ck.get('step', -1)
    status = ck.get('status', 'UNKNOWN')
    print(f'step={step} status={status}')
    if step != 225:
        sys.exit(1)
except Exception as e:
    print(f'error={e}')
    sys.exit(1)
" 2>&1)
        VERIFY_RC=$?
        echo "  Checkpoint verification: $VERIFY (exit $VERIFY_RC)"
        if [ $VERIFY_RC -eq 0 ]; then
            echo "  [OK] Training completed 225/225 steps. Checkpoint verified."
            echo "STATUS: TRAIN_COMPLETE" > "$RUN_DIR/status.txt"
            TRAIN_OK=1
        else
            echo "  [FAIL] Checkpoint verification failed (step != 225 or load error)."
            echo "STATUS: TRAIN_VERIFY_FAIL" > "$RUN_DIR/status.txt"
            TRAIN_OK=0
        fi
    else
        echo "  [FAIL] Checkpoint file not found: $CKPT"
        echo "STATUS: TRAIN_NO_CHECKPOINT" > "$RUN_DIR/status.txt"
        TRAIN_OK=0
    fi
elif [ $RC -eq 3 ]; then
    echo "  [TIMEOUT] Training stopped due to timeout (exit 3). PARTIAL checkpoint saved."
    echo "STATUS: TRAIN_TIMEOUT_PARTIAL" > "$RUN_DIR/status.txt"
    TRAIN_OK=0
elif [ $RC -eq 1 ]; then
    echo "  [FAIL] Training failed with NaN/Inf (exit 1). No checkpoint saved."
    echo "STATUS: TRAIN_NAN_INF" > "$RUN_DIR/status.txt"
    TRAIN_OK=0
else
    echo "  [FAIL] Training failed (exit $RC)."
    echo "STATUS: TRAIN_FAIL" > "$RUN_DIR/status.txt"
    TRAIN_OK=0
fi
echo "  Training: done (exit $RC, TRAIN_OK=$TRAIN_OK)"

# ---- 6. (Wall-clock watchdog T0 is set at the start of the script, never reset) ----

# ---- 7. Track A: NIAH eval on base checkpoint ----
echo ""
echo "=== Phase 7: Track A — NIAH eval on base checkpoint ==="
if [ $TRAIN_OK -ne 1 ]; then
    echo "  [SKIP] Training incomplete ($(cat "$RUN_DIR/status.txt" 2>/dev/null || echo "UNKNOWN")). Skipping Track A base."
elif [ $(elapsed) -gt $WALL_CLOCK_LIMIT ]; then
    echo "  [WALL-CLOCK] Elapsed > 4h30m. Skipping Track A base."
else
    python3 src/eval/niah.py \
        --ckpt "checkpoints/dense_129m_lc4096_final.pt" \
        --tokenizer "data/tokenizer/tokenizer.json" \
        --haystack "data/corpus/val.txt" \
        --lengths 512 1024 2048 4096 \
        --depths 0.1 0.25 0.5 0.75 0.9 \
        --rope-ext-factor 2.0 \
        --out "$RUN_DIR/results/niah_base.json" \
        2>&1 | tee "$RUN_DIR/logs/niah_base.log"
    RC=${PIPESTATUS[0]}
    echo "  NIAH base: exit $RC"
fi

# ---- 8. Track A: NIAH eval on fine-tuned checkpoint ----
echo ""
echo "=== Phase 8: Track A — NIAH eval on fine-tuned checkpoint ==="
if [ $TRAIN_OK -ne 1 ]; then
    echo "  [SKIP] Training incomplete ($(cat "$RUN_DIR/status.txt" 2>/dev/null || echo "UNKNOWN")). Skipping Track A fine-tuned."
elif [ $(elapsed) -gt $WALL_CLOCK_LIMIT ]; then
    echo "  [WALL-CLOCK] Elapsed > 4h30m. Skipping Track A fine-tuned."
else
    python3 src/eval/niah.py \
        --ckpt "$CKPT" \
        --tokenizer "data/tokenizer/tokenizer.json" \
        --haystack "data/corpus/val.txt" \
        --lengths 512 1024 2048 4096 \
        --depths 0.1 0.25 0.5 0.75 0.9 \
        --rope-ext-factor 2.0 \
        --out "$RUN_DIR/results/niah_finetuned.json" \
        2>&1 | tee "$RUN_DIR/logs/niah_finetuned.log"
    RC=${PIPESTATUS[0]}
    echo "  NIAH fine-tuned: exit $RC"
fi

# ---- 9. Track B: held-out test on base checkpoint ----
echo ""
echo "=== Phase 9: Track B — held-out test on base checkpoint ==="
if [ $TRAIN_OK -ne 1 ]; then
    echo "  [SKIP] Training incomplete ($(cat "$RUN_DIR/status.txt" 2>/dev/null || echo "UNKNOWN")). Skipping Track B base."
elif [ $(elapsed) -gt $WALL_CLOCK_LIMIT ]; then
    echo "  [WALL-CLOCK] Elapsed > 4h30m. Skipping Track B base."
else
    python3 experiments/07_needle_ft/scripts/eval_needle_test.py \
        "checkpoints/dense_129m_lc4096_final.pt" \
        "$RUN_DIR/results/needle_test_base.json" \
        2>&1 | tee "$RUN_DIR/logs/needle_test_base.log"
    RC=${PIPESTATUS[0]}
    echo "  Held-out test base: exit $RC"
fi

# ---- 10. Track B: held-out test on fine-tuned checkpoint ----
echo ""
echo "=== Phase 10: Track B — held-out test on fine-tuned checkpoint ==="
if [ $TRAIN_OK -ne 1 ]; then
    echo "  [SKIP] Training incomplete ($(cat "$RUN_DIR/status.txt" 2>/dev/null || echo "UNKNOWN")). Skipping Track B fine-tuned."
elif [ $(elapsed) -gt $WALL_CLOCK_LIMIT ]; then
    echo "  [WALL-CLOCK] Elapsed > 4h30m. Skipping Track B fine-tuned."
else
    python3 experiments/07_needle_ft/scripts/eval_needle_test.py \
        "$CKPT" \
        "$RUN_DIR/results/needle_test_finetuned.json" \
        2>&1 | tee "$RUN_DIR/logs/needle_test_finetuned.log"
    RC=${PIPESTATUS[0]}
    echo "  Held-out test fine-tuned: exit $RC"
fi

# ---- 11. Aggregate the comparison ----
echo ""
echo "=== Phase 11: Aggregate comparison ==="
# Read the training status
TRAIN_STATUS="UNKNOWN"
if [ -f "$RUN_DIR/status.txt" ]; then
    TRAIN_STATUS=$(cat "$RUN_DIR/status.txt" | sed 's/STATUS: //')
fi
export NEEDLE_FT_TRAIN_STATUS="$TRAIN_STATUS"
python3 -c "
import json, os

run_dir = os.environ['NEEDLE_FT_RUN_DIR']
train_status = os.environ.get('NEEDLE_FT_TRAIN_STATUS', 'UNKNOWN')
results = {}

for name in ['niah_base', 'niah_finetuned', 'needle_test_base', 'needle_test_finetuned']:
    path = os.path.join(run_dir, 'results', f'{name}.json')
    if os.path.exists(path):
        with open(path) as f:
            results[name] = json.load(f)
    else:
        results[name] = {'error': 'file not found (evaluation skipped or failed)'}

# Compute the comparison
comparison = {
    'training_status': train_status,
    'evaluations_run': train_status == 'TRAIN_COMPLETE',
    'niah': {
        'base_accuracy': results.get('niah_base', {}).get('accuracy', None),
        'finetuned_accuracy': results.get('niah_finetuned', {}).get('accuracy', None),
        'delta': None,
    },
    'needle_test': {
        'base_accuracy': results.get('needle_test_base', {}).get('accuracy', None),
        'finetuned_accuracy': results.get('needle_test_finetuned', {}).get('accuracy', None),
        'delta': None,
    },
}
if comparison['niah']['base_accuracy'] is not None and comparison['niah']['finetuned_accuracy'] is not None:
    comparison['niah']['delta'] = comparison['niah']['finetuned_accuracy'] - comparison['niah']['base_accuracy']
if comparison['needle_test']['base_accuracy'] is not None and comparison['needle_test']['finetuned_accuracy'] is not None:
    comparison['needle_test']['delta'] = comparison['needle_test']['finetuned_accuracy'] - comparison['needle_test']['base_accuracy']

# Add the by-length and by-depth details
for track in ['niah', 'needle_test']:
    base_key = f'{track}_base'
    ft_key = f'{track}_finetuned'
    if base_key in results and ft_key in results:
        comparison[track]['base_by_length'] = results[base_key].get('by_length', {})
        comparison[track]['ft_by_length'] = results[ft_key].get('by_length', {})
        comparison[track]['base_by_depth'] = results[base_key].get('by_depth', {})
        comparison[track]['ft_by_depth'] = results[ft_key].get('by_depth', {})

with open(os.path.join(run_dir, 'results', 'comparison.json'), 'w') as f:
    json.dump(comparison, f, indent=2)
print(f'  Comparison saved: {run_dir}/results/comparison.json')
print(f'  NIAH: base={comparison[\"niah\"][\"base_accuracy\"]}, ft={comparison[\"niah\"][\"finetuned_accuracy\"]}, delta={comparison[\"niah\"][\"delta\"]}')
print(f'  Needle test: base={comparison[\"needle_test\"][\"base_accuracy\"]}, ft={comparison[\"needle_test\"][\"finetuned_accuracy\"]}, delta={comparison[\"needle_test\"][\"delta\"]}')
" 2>&1 | tee "$RUN_DIR/logs/aggregate.log"

# ---- 12. Final status ----
echo ""
echo "=== Needle-FT Orchestration DONE ==="
echo "  Run directory: ${RUN_DIR}"
echo "  Checkpoint: ${RUN_DIR}/checkpoints/needle_ft_20261129.pt"
echo "  Results: ${RUN_DIR}/results/"
echo "  Logs: ${RUN_DIR}/logs/"
echo "  Elapsed: $(elapsed)s / $WALL_CLOCK_LIMIT s"

# Write the final status
if [ -f "$RUN_DIR/status.txt" ]; then
    STATUS=$(cat "$RUN_DIR/status.txt")
    echo "$STATUS"
    # Add a clear indication if the evaluations were skipped
    if [ $TRAIN_OK -ne 1 ]; then
        echo "  [NOTE] Evaluations were SKIPPED because training did not complete 225/225 steps."
        echo "  [NOTE] No evaluation results were generated. Do NOT interpret missing results as PASS."
    fi
else
    echo "STATUS: OK" > "$RUN_DIR/status.txt"
    echo "STATUS: OK"
fi

# Exit code: 0 = COMPLETE, 3 = PARTIAL/TIME_LIMIT, 1 = FAILED
case $(cat "$RUN_DIR/status.txt" 2>/dev/null) in
    "STATUS: TRAIN_COMPLETE") exit 0 ;;
    "STATUS: TRAIN_TIMEOUT_PARTIAL"|"STATUS: TIME_LIMIT") exit 3 ;;
    *) exit 1 ;;
esac
