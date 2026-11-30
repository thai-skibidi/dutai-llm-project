#!/usr/bin/env bash
# Needle-FT v2 Orchestration — FIXED causal loss
#
# Key changes from v1:
#   1. FIXED causal loss: labels = [-100]*(P-1) + response_ids + [-100]
#   2. LARGER code pool: 100 train, 20 val, 20 test (disjoint)
#   3. More context lengths: [512, 1024, 2048, 4096]
#   4. Track first-token accuracy and full exact match separately
#   5. Early stopping: stop if val EM doesn't improve for 3 intervals
#
# Usage:
#   bash experiments/07_needle_ft/scripts/run_needle_ft_v2.sh
#
# Exit codes:
#   0 = success
#   1 = NaN/Inf
#   2 = config error
#   3 = timeout (PARTIAL saved)

set -euo pipefail

# ---- Constants ----
CHECKPOINT="checkpoints/dense_129m_lc4096_final.pt"
CONFIG="config/dense_129m_lc4096_sft.yaml"
TOKENIZER="data/tokenizer/tokenizer.json"
HAYSTACK="data/corpus/val.txt"

# Run directory
TS="$(date -u +%Y%m%d_%H%M%S)"
RUN_DIR="experiments/07_needle_ft/runs/RETRAIN_${TS}"
mkdir -p "${RUN_DIR}/checkpoints" "${RUN_DIR}/data" "${RUN_DIR}/logs" "${RUN_DIR}/results"

echo "=== Needle-FT v2 Orchestration (FIXED causal loss) ==="
echo "  Run directory: ${RUN_DIR}"
echo "  Base checkpoint: ${CHECKPOINT}"
echo "  Output checkpoint: ${RUN_DIR}/checkpoints/needle_ft_v2.pt"

# ---- SHA256 check (before) ----
echo ""
echo "=== SHA256 check (before) ==="
SHA_BEFORE="$(sha256sum ${CHECKPOINT} | cut -d' ' -f1)"
echo "  SHA256 (before): ${SHA_BEFORE}"

# ---- Phase 1: CPU-only preflight ----
echo ""
echo "=== Phase 1: CPU-only preflight ==="
NEEDLE_FT_RUN_DIR="${RUN_DIR}" python3 experiments/07_needle_ft/scripts/preflight_check.py 2>&1 | tee "${RUN_DIR}/logs/preflight.log"
RC="${PIPESTATUS[0]}"
if [ "${RC}" -ne 0 ]; then
    echo "  [FAIL] Preflight failed (exit ${RC}). Stopping."
    exit 1
fi
echo "  Preflight: PASS"

# ---- Phase 2: Dataset generation (v2) ----
echo ""
echo "=== Phase 2: Dataset generation (v2) ==="
NEEDLE_FT_RUN_DIR="${RUN_DIR}" python3 experiments/07_needle_ft/scripts/generate_needle_data_v2.py 2>&1 | tee "${RUN_DIR}/logs/generate.log"
RC="${PIPESTATUS[0]}"
if [ "${RC}" -ne 0 ]; then
    echo "  [FAIL] Dataset generation failed (exit ${RC}). Stopping."
    exit 1
fi
echo "  Dataset: generated (v2)"

# ---- Phase 3: Unit test: causal shift ----
echo ""
echo "=== Phase 3: Unit test: causal shift ==="
python3 experiments/07_needle_ft/scripts/test_causal_shift.py 2>&1 | tee "${RUN_DIR}/logs/test_causal_shift.log"
RC="${PIPESTATUS[0]}"
if [ "${RC}" -ne 0 ]; then
    echo "  [FAIL] Causal shift unit test failed (exit ${RC}). Stopping."
    exit 1
fi
echo "  Causal shift unit test: PASS"

# ---- Phase 4: GPU preflight ----
echo ""
echo "=== Phase 4: GPU preflight ==="
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
python3 -c "
import torch
if not torch.cuda.is_available():
    print('  [FAIL] CUDA is not available.')
    exit(1)
free, total = torch.cuda.mem_get_info()
print(f'  GPU: {torch.cuda.get_device_name(0)}')
print(f'  VRAM: {free/1e9:.2f} GB free / {total/1e9:.2f} GB total')
if free/1e9 < 4.0:
    print('  [FAIL] Insufficient VRAM (< 4.0 GB). Stopping.')
    exit(1)
print('  GPU preflight: PASS')
" 2>&1 | tee "${RUN_DIR}/logs/gpu_preflight.log"
RC="${PIPESTATUS[0]}"
if [ "${RC}" -ne 0 ]; then
    echo "  [FAIL] GPU preflight failed (exit ${RC}). Stopping."
    exit 1
fi

# ---- Phase 5: Training (v2, FIXED causal loss) ----
echo ""
echo "=== Phase 5: Training (v2, FIXED causal loss) ==="
NEEDLE_FT_RUN_DIR="${RUN_DIR}" python3 experiments/07_needle_ft/scripts/train_needle_ft_v2.py "${RUN_DIR}/checkpoints/needle_ft_v2.pt" 2>&1 | tee "${RUN_DIR}/logs/train.log"
RC="${PIPESTATUS[0]}"
if [ "${RC}" -ne 0 ]; then
    echo "  [FAIL] Training failed (exit ${RC}). Stopping."
    exit ${RC}
fi
echo "  Training: done (v2, FIXED causal loss)"

# ---- Phase 6: SHA256 check (after) ----
echo ""
echo "=== SHA256 check (after) ==="
SHA_AFTER="$(sha256sum ${CHECKPOINT} | cut -d' ' -f1)"
echo "  SHA256 (after): ${SHA_AFTER}"
if [ "${SHA_BEFORE}" != "${SHA_AFTER}" ]; then
    echo "  [FAIL] Source checkpoint changed! Stopping."
    exit 1
fi
echo "  Source checkpoint: UNCHANGED"

# ---- Phase 7: Track A — NIAH eval on base checkpoint ----
echo ""
echo "=== Phase 7: Track A — NIAH eval on base checkpoint ==="
python3 src/eval/niah.py     --ckpt ${CHECKPOINT}     --tokenizer ${TOKENIZER}     --haystack ${HAYSTACK}     --lengths 512 1024 2048 4096     --depths 0.1 0.25 0.5 0.75 0.9     --rope-ext-factor 2.0     --out "${RUN_DIR}/results/niah_base_v2.json" 2>&1 | tee "${RUN_DIR}/logs/niah_base_v2.log"
RC="${PIPESTATUS[0]}"
echo "  NIAH base: exit ${RC}"

# ---- Phase 8: Track A — NIAH eval on fine-tuned checkpoint ----
echo ""
echo "=== Phase 8: Track A — NIAH eval on fine-tuned checkpoint ==="
python3 src/eval/niah.py     --ckpt "${RUN_DIR}/checkpoints/needle_ft_v2.pt"     --tokenizer ${TOKENIZER}     --haystack ${HAYSTACK}     --lengths 512 1024 2048 4096     --depths 0.1 0.25 0.5 0.75 0.9     --rope-ext-factor 2.0     --out "${RUN_DIR}/results/niah_finetuned_v2.json" 2>&1 | tee "${RUN_DIR}/logs/niah_finetuned_v2.log"
RC="${PIPESTATUS[0]}"
echo "  NIAH fine-tuned: exit ${RC}"

# ---- Phase 9: Track B — held-out test on base checkpoint ----
echo ""
echo "=== Phase 9: Track B — held-out test on base checkpoint ==="
NEEDLE_FT_RUN_DIR="${RUN_DIR}" python3 experiments/07_needle_ft/scripts/eval_needle_test.py "${CHECKPOINT}" "${RUN_DIR}/results/needle_test_base_v2.json" 2>&1 | tee "${RUN_DIR}/logs/needle_test_base_v2.log"
RC="${PIPESTATUS[0]}"
echo "  Held-out test base: exit ${RC}"

# ---- Phase 10: Track B — held-out test on fine-tuned checkpoint ----
echo ""
echo "=== Phase 10: Track B — held-out test on fine-tuned checkpoint ==="
NEEDLE_FT_RUN_DIR="${RUN_DIR}" python3 experiments/07_needle_ft/scripts/eval_needle_test.py "${RUN_DIR}/checkpoints/needle_ft_v2.pt" "${RUN_DIR}/results/needle_test_finetuned_v2.json" 2>&1 | tee "${RUN_DIR}/logs/needle_test_finetuned_v2.log"
RC="${PIPESTATUS[0]}"
echo "  Held-out test fine-tuned: exit ${RC}"

# ---- Phase 11: Aggregate comparison ----
echo ""
echo "=== Phase 11: Aggregate comparison ==="
python3 -c "
import json
import os

RUN_DIR = os.environ.get('RUN_DIR', '')
results = {}

# Load NIAH base
try:
    with open(os.path.join(RUN_DIR, 'results/niah_base_v2.json')) as f:
        results['niah_base'] = json.load(f).get('accuracy')
except:
    results['niah_base'] = None

# Load NIAH fine-tuned
try:
    with open(os.path.join(RUN_DIR, 'results/niah_finetuned_v2.json')) as f:
        results['niah_finetuned'] = json.load(f).get('accuracy')
except:
    results['niah_finetuned'] = None

# Load held-out test base
try:
    with open(os.path.join(RUN_DIR, 'results/needle_test_base_v2.json')) as f:
        results['test_base'] = json.load(f).get('accuracy')
except:
    results['test_base'] = None

# Load held-out test fine-tuned
try:
    with open(os.path.join(RUN_DIR, 'results/needle_test_finetuned_v2.json')) as f:
        results['test_finetuned'] = json.load(f).get('accuracy')
except:
    results['test_finetuned'] = None

# Compute deltas
results['niah_delta'] = (results['niah_finetuned'] - results['niah_base']) if (results['niah_finetuned'] is not None and results['niah_base'] is not None) else None
results['test_delta'] = (results['test_finetuned'] - results['test_base']) if (results['test_finetuned'] is not None and results['test_base'] is not None) else None

# Save comparison
with open(os.path.join(RUN_DIR, 'results/comparison_v2.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f'  Comparison saved: {RUN_DIR}/results/comparison_v2.json')
print(f'  NIAH: base={results["niah_base"]}, ft={results["niah_finetuned"]}, delta={results["niah_delta"]}')
print(f'  Held-out test: base={results["test_base"]}, ft={results["test_finetuned"]}, delta={results["test_delta"]}')
" 2>&1 | tee "${RUN_DIR}/logs/comparison_v2.log"

# ---- Phase 12: Final status ----
echo ""
echo "=== Needle-FT v2 Orchestration DONE ==="
echo "  Run directory: ${RUN_DIR}"
echo "  Checkpoint: ${RUN_DIR}/checkpoints/needle_ft_v2.pt"
echo "  Results: ${RUN_DIR}/results/"
echo "  Logs: ${RUN_DIR}/logs/"
echo "  Source checkpoint SHA256: UNCHANGED"
echo "STATUS: V2_COMPLETE"
