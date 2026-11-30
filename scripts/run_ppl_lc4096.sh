#!/usr/bin/env bash
# PPL evaluation for LC4096 final checkpoint (independent, single-GPU).
#
# Runs: python3 src/eval/ppl.py --ckpt checkpoints/dense_129m_lc4096_final.pt
#       --test data/corpus/test.txt --tokenizer data/tokenizer/tokenizer.json
#
# Preflight:
#   - Checkpoint, dataset, tokenizer must exist.
#   - GPU0 must have >= 4 GB free VRAM (single-GPU evaluation).
#   - Log file must NOT exist (refuse to overwrite).
#
# Output: logs/ppl_dense_129m_lc4096_final.txt (stdout + stderr).
# Exit code: the exact exit code of the benchmark.
set -uo pipefail

cd /workspace

CKPT="checkpoints/dense_129m_lc4096_final.pt"
TEST="data/corpus/test.txt"
TOKENIZER="data/tokenizer/tokenizer.json"
LOG="logs/ppl_dense_129m_lc4096_final.txt"
NEED_VRAM_GB=4

echo "=== PPL LC4096: Preflight ==="

# 1. Check checkpoint, dataset, tokenizer
if [ ! -f "$CKPT" ]; then
    echo "FAIL: checkpoint not found: $CKPT"
    exit 1
fi
if [ ! -f "$TEST" ]; then
    echo "FAIL: dataset not found: $TEST"
    exit 1
fi
if [ ! -f "$TOKENIZER" ]; then
    echo "FAIL: tokenizer not found: $TOKENIZER"
    exit 1
fi
echo "  Checkpoint: $CKPT (exists)"
echo "  Dataset: $TEST (exists)"
echo "  Tokenizer: $TOKENIZER (exists)"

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

# 4. Run the PPL evaluation
echo "=== Running PPL LC4096 (this is the long part) ==="
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
python3 src/eval/ppl.py \
    --ckpt "$CKPT" \
    --test "$TEST" \
    --tokenizer "$TOKENIZER" \
    2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}

echo ""
echo "=== PPL LC4096 DONE (exit $RC) ==="
echo "  Log: $LOG"
exit $RC
