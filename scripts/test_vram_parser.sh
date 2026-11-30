#!/usr/bin/env bash
# Test the VRAM parser with known sample data (the actual rocm-smi output format)
set -uo pipefail

# Sample 1: the actual rocm-smi output format (from the investigation)
SAMPLE1='GPU[0]		: VRAM Total Memory (B): 17095983104
GPU[0]		: VRAM Total Used Memory (B): 16540160000
GPU[1]		: VRAM Total Memory (B): 17095983104
GPU[1]		: VRAM Total Used Memory (B): 16544370688
GPU[2]		: VRAM Total Memory (B): 536870912
GPU[2]		: VRAM Total Used Memory (B): 50626560'

# Sample 2: GPU0 with 15 GB free (the user's scenario)
SAMPLE2='GPU[0]		: VRAM Total Memory (B): 17095983104
GPU[0]		: VRAM Total Used Memory (B): 536870912
GPU[1]		: VRAM Total Memory (B): 17095983104
GPU[1]		: VRAM Total Used Memory (B): 536870912
GPU[2]		: VRAM Total Memory (B): 536870912
GPU[2]		: VRAM Total Used Memory (B): 50626560'

# Sample 3: malformed (missing the (B): prefix)
SAMPLE3='GPU[0]: Total Memory: 17095983104
GPU[0]: Used Memory: 16540160000'

parse_vram() {
    local ROCMSMI_OUT="$1"
    local VRAM_TOTAL_LINE VRAM_USED_LINE VRAM_TOTAL_BYTES VRAM_USED_BYTES
    VRAM_TOTAL_LINE=$(echo "$ROCMSMI_OUT" | grep 'GPU\[0\]' | grep 'VRAM Total Memory (B):' | head -1)
    VRAM_USED_LINE=$(echo "$ROCMSMI_OUT" | grep 'GPU\[0\]' | grep 'VRAM Total Used Memory (B):' | head -1)
    if [ -z "$VRAM_TOTAL_LINE" ] || [ -z "$VRAM_USED_LINE" ]; then
        echo "UNKNOWN"
        return
    fi
    VRAM_TOTAL_BYTES=$(echo "$VRAM_TOTAL_LINE" | grep -oP '(?<=\(B\): )\d+' | head -1)
    VRAM_USED_BYTES=$(echo "$VRAM_USED_LINE" | grep -oP '(?<=\(B\): )\d+' | head -1)
    if ! [[ "$VRAM_TOTAL_BYTES" =~ ^[0-9]+$ ]] || ! [[ "$VRAM_USED_BYTES" =~ ^[0-9]+$ ]]; then
        echo "UNKNOWN"
        return
    fi
    if [ "$VRAM_TOTAL_BYTES" -le 0 ] || [ "$VRAM_USED_BYTES" -gt "$VRAM_TOTAL_BYTES" ]; then
        echo "UNKNOWN"
        return
    fi
    local VRAM_TOTAL_GB=$(( VRAM_TOTAL_BYTES / 1073741824 ))
    local VRAM_USED_GB=$(( VRAM_USED_BYTES / 1073741824 ))
    local VRAM_FREE_GB=$(( (VRAM_TOTAL_BYTES - VRAM_USED_BYTES) / 1073741824 ))
    echo "Total=${VRAM_TOTAL_GB}GiB Used=${VRAM_USED_GB}GiB Free=${VRAM_FREE_GB}GiB"
}

echo "  Sample 1 (actual format, ~0.5 GB free): $(parse_vram "$SAMPLE1")"
echo "  Sample 2 (15 GB free): $(parse_vram "$SAMPLE2")"
echo "  Sample 3 (malformed): $(parse_vram "$SAMPLE3")"
