#!/usr/bin/env bash
# SFT (Supervised Fine-Tuning) for LC4096 final checkpoint (independent, single-GPU).
#
# Runs: python3 src/train.py --config config/dense_129m_lc4096_sft.yaml
#
# Preflight:
#   - Checkpoint (dense_129m_lc4096_final.pt), dataset, and metadata must exist.
#   - GPU0 must have >= 4 GiB free VRAM (single-GPU SFT).
#   - Log file must NOT exist (refuse to overwrite).
#
# Output: logs/dense_129m_lc4096_sft.jsonl (training log)
#         checkpoints/dense_129m_lc4096_sft_final.pt (the SFT checkpoint)
# Exit code: the exact exit code of the training.
set -uo pipefail

cd /workspace

CKPT="checkpoints/dense_129m_lc4096_final.pt"
TRAIN_BIN="data/sft/sft_train.bin"
SFT_META="data/sft/sft_train_meta.json"
LOG="logs/dense_129m_lc4096_sft.jsonl"
NEED_VRAM_GB=4

echo "=== SFT LC4096: Preflight ==="

# 1. Check checkpoint, dataset, metadata
if [ ! -f "$CKPT" ]; then
    echo "FAIL: checkpoint not found: $CKPT"
    exit 1
fi
if [ ! -f "$TRAIN_BIN" ]; then
    echo "FAIL: dataset not found: $TRAIN_BIN"
    exit 1
fi
if [ ! -f "$SFT_META" ]; then
    echo "FAIL: metadata not found: $SFT_META"
    exit 1
fi
echo "  Checkpoint: $CKPT (exists)"
echo "  Dataset: $TRAIN_BIN (exists)"
echo "  Metadata: $SFT_META (exists)"

# 2. Check log file (refuse to overwrite)
if [ -f "$LOG" ]; then
    echo "FAIL: log file already exists: $LOG"
    echo "  To run anyway, move or delete the old log first:"
    echo "    mv $LOG ${LOG}.$(date +%Y%m%d_%H%M%S).bak"
    exit 1
fi
echo "  Log: $LOG (does not exist, safe to write)"

# 3. Check GPU0 VRAM (read rocm-smi output ONCE, parse Total and Used separately)
echo "  Checking GPU0 VRAM (need >= ${NEED_VRAM_GB} GiB)..."
ROCMSMI_OUT=$(rocm-smi --showmeminfo vram 2>/dev/null)
if [ -z "$ROCMSMI_OUT" ]; then
    echo "FAIL: could not read GPU0 VRAM from rocm-smi (UNKNOWN)"
    exit 1
fi
VRAM_TOTAL_LINE=$(echo "$ROCMSMI_OUT" | grep 'GPU\[0\]' | grep 'VRAM Total Memory (B):' | head -1)
VRAM_USED_LINE=$(echo "$ROCMSMI_OUT" | grep 'GPU\[0\]' | grep 'VRAM Total Used Memory (B):' | head -1)
if [ -z "$VRAM_TOTAL_LINE" ] || [ -z "$VRAM_USED_LINE" ]; then
    echo "FAIL: could not parse GPU0 VRAM lines (UNKNOWN)"
    exit 1
fi
# Extract the number AFTER "(B):" (the value at the END of the line, not the 0 in GPU[0])
VRAM_TOTAL_BYTES=$(echo "$VRAM_TOTAL_LINE" | grep -oP '(?<=\(B\): )\d+' | head -1)
VRAM_USED_BYTES=$(echo "$VRAM_USED_LINE" | grep -oP '(?<=\(B\): )\d+' | head -1)
# Validate: both must be valid integers
if ! [[ "$VRAM_TOTAL_BYTES" =~ ^[0-9]+$ ]] || ! [[ "$VRAM_USED_BYTES" =~ ^[0-9]+$ ]]; then
    echo "FAIL: GPU0 VRAM values are not valid integers (UNKNOWN)"
    exit 1
fi
# Validate: Total > 0 and Used <= Total
if [ "$VRAM_TOTAL_BYTES" -le 0 ]; then
    echo "FAIL: GPU0 VRAM total is not > 0 (UNKNOWN)"
    exit 1
fi
if [ "$VRAM_USED_BYTES" -gt "$VRAM_TOTAL_BYTES" ]; then
    echo "FAIL: GPU0 VRAM used > total (UNKNOWN)"
    exit 1
fi
VRAM_TOTAL_GB=$(( VRAM_TOTAL_BYTES / 1073741824 ))
VRAM_USED_GB=$(( VRAM_USED_BYTES / 1073741824 ))
VRAM_FREE_GB=$(( (VRAM_TOTAL_BYTES - VRAM_USED_BYTES) / 1073741824 ))
echo "  GPU0: Total = ${VRAM_TOTAL_GB} GiB, Used = ${VRAM_USED_GB} GiB, Free = ${VRAM_FREE_GB} GiB (need >= ${NEED_VRAM_GB} GiB)"
if [ "$VRAM_FREE_GB" -lt "$NEED_VRAM_GB" ]; then
    echo "FAIL: GPU0 has insufficient VRAM (${VRAM_FREE_GB} GiB < ${NEED_VRAM_GB} GiB)"
    echo "  Free the GPU before running."
    exit 1
fi
echo "  Resource gate: PASS"
echo ""

# 4. Run the SFT training
echo "=== Running SFT LC4096 (this is the long part) ==="
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
python3 src/train.py --config config/dense_129m_lc4096_sft.yaml 2>&1 | tee "logs/dense_129m_lc4096_sft_run.log"
RC=${PIPESTATUS[0]}

echo ""
echo "=== SFT LC4096 DONE (exit $RC) ==="
echo "  Log: $LOG"
echo "  Checkpoint: checkpoints/dense_129m_lc4096_sft_final.pt"
exit $RC
