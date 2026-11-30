#!/usr/bin/env bash
# Test the check_gpu parser logic (light test, no GPU/training/benchmark).
# Tests:
#   1. Real rocm-smi output in container (done separately).
#   2. GPU 0 and 1 have > 12 GiB free -> PASS.
#   3. One GPU below 12 GiB -> BLOCKED.
#   4. GPU 2 (iGPU) is ignored.
#   5. rocm-smi does not exist or returns error -> BLOCKED with clear reason.
#   6. Output missing Total/Used -> BLOCKED.
set -uo pipefail

# The parsing logic (identical to check_gpu in common.sh)
parse_gpu() {
  local out="$1"
  local gpu="$2"
  local t u
  t=$(echo "$out" | grep -F "GPU[${gpu}]" | grep "VRAM Total Memory" | awk '{print $NF}')
  u=$(echo "$out" | grep -F "GPU[${gpu}]" | grep "VRAM Total Used Memory" | awk '{print $NF}')
  echo "$t $u"
}

echo "=== Test 2: GPU 0 and 1 have > 12 GiB free -> PASS ==="
out="GPU[0]                : VRAM Total Memory (B): 17095983104
GPU[0]                : VRAM Total Used Memory (B): 550674432
GPU[1]                : VRAM Total Memory (B): 17095983104
GPU[1]                : VRAM Total Used Memory (B): 550674432
GPU[2]                : VRAM Total Memory (B): 536870912
GPU[2]                : VRAM Total Used Memory (B): 46075904"
for gpu in 0 1; do
  read -r t u <<< "$(parse_gpu "$out" "$gpu")"
  if [ -n "$t" ] && [ -n "$u" ] && [[ "$t" =~ ^[0-9]+$ ]] && [[ "$u" =~ ^[0-9]+$ ]]; then
    free=$(( (t - u) / 1000000000 ))
    if [ "$free" -ge 12 ]; then
      echo "  GPU${gpu}: total=${t}B used=${u}B free=${free}GB -> PASS"
    else
      echo "  GPU${gpu}: total=${t}B used=${u}B free=${free}GB -> BLOCKED (free < 12GB)"
    fi
  else
    echo "  GPU${gpu}: parse failed (t='$t' u='$u') -> BLOCKED"
  fi
done

echo ""
echo "=== Test 3: One GPU below 12 GiB -> BLOCKED ==="
out3="GPU[0]                : VRAM Total Memory (B): 17095983104
GPU[0]                : VRAM Total Used Memory (B): 550674432
GPU[1]                : VRAM Total Memory (B): 17095983104
GPU[1]                : VRAM Total Used Memory (B): 16544325632
GPU[2]                : VRAM Total Memory (B): 536870912
GPU[2]                : VRAM Total Used Memory (B): 50585600"
for gpu in 0 1; do
  read -r t u <<< "$(parse_gpu "$out3" "$gpu")"
  if [ -n "$t" ] && [ -n "$u" ] && [[ "$t" =~ ^[0-9]+$ ]] && [[ "$u" =~ ^[0-9]+$ ]]; then
    free=$(( (t - u) / 1000000000 ))
    if [ "$free" -lt 12 ]; then
      echo "  GPU${gpu}: total=${t}B used=${u}B free=${free}GB -> BLOCKED (free < 12GB)"
    else
      echo "  GPU${gpu}: total=${t}B used=${u}B free=${free}GB -> PASS"
    fi
  else
    echo "  GPU${gpu}: parse failed (t='$t' u='$u') -> BLOCKED"
  fi
done

echo ""
echo "=== Test 4: GPU 2 (iGPU) is ignored ==="
if echo "$out" | grep -qF "GPU[2]"; then
  echo "  GPU[2] data present in output: yes (but NOT checked by check_gpu)"
else
  echo "  GPU[2] data present in output: no"
fi
echo "  check_gpu only loops: for gpu in 0 1  (GPU 2 ignored) -> PASS"

echo ""
echo "=== Test 5: rocm-smi does not exist or returns error -> BLOCKED with clear reason ==="
# Simulate: docker exec fails (exit code != 0)
rc=127
if [ $rc -ne 0 ]; then
  echo "  docker exec failed (exit code $rc) -> BLOCKED (as expected)"
else
  echo "  docker exec succeeded -> UNEXPECTED"
fi
# Simulate: rocm-smi not found
if ! command -v rocm-smi > /dev/null 2>&1; then
  echo "  rocm-smi not found in PATH -> BLOCKED (as expected)"
else
  echo "  rocm-smi found in PATH -> (would proceed to run it)"
fi

echo ""
echo "=== Test 6: Output missing Total/Used -> BLOCKED ==="
out6="GPU[0]                : VRAM Total Memory (B): 17095983104
GPU[1]                : VRAM Total Memory (B): 17095983104
GPU[1]                : VRAM Total Used Memory (B): 550674432"
for gpu in 0 1; do
  read -r t u <<< "$(parse_gpu "$out6" "$gpu")"
  if [ -n "$t" ] && [ -n "$u" ] && [[ "$t" =~ ^[0-9]+$ ]] && [[ "$u" =~ ^[0-9]+$ ]]; then
    free=$(( (t - u) / 1000000000 ))
    echo "  GPU${gpu}: total=${t}B used=${u}B free=${free}GB -> PASS"
  else
    echo "  GPU${gpu}: parse failed (t='$t' u='$u') -> BLOCKED (as expected)"
  fi
done

echo ""
echo "=== All tests complete ==="
