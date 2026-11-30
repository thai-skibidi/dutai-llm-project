#!/usr/bin/env bash
# Test harness for the Needle-FT orchestration script.
#
# Creates a temporary test environment with mock trainer/evaluation scripts,
# runs a modified copy of the orchestration script, and checks the results.
#
# Scenarios:
#   1. Trainer exit 0, step=225: evaluations allowed.
#   2. Trainer exit 3, step<225: all evaluations skipped.
#   3. Trainer exit 1 (NaN/Inf): evaluations skipped.
#   4. Elapsed > 4h30m: no subsequent phases start.
#   5. Training ends at 3h: watchdog has only 1h30m remaining.
#   6. Final status distinguishes COMPLETE, PARTIAL, FAILED, TIME_LIMIT.
#
# CPU-only. No GPU. No training. No inference.
set -uo pipefail

# ---- 0. Setup ----
TEST_DIR=$(mktemp -d /tmp/needle_ft_test_XXXXXX)
MOCK_DIR="$TEST_DIR/mocks"
mkdir -p "$MOCK_DIR"

echo "=== Test Harness: Needle-FT Orchestration ==="
echo "  Test directory: $TEST_DIR"

# ---- 1. Create mock scripts ----
# Mock preflight (exit 0)
cat > "$MOCK_DIR/mock_preflight.py" << 'EOF'
import sys
print("  [MOCK] Preflight: PASS")
sys.exit(0)
EOF

# Mock generate (exit 0)
cat > "$MOCK_DIR/mock_generate.py" << 'EOF'
import sys
print("  [MOCK] Dataset: generated")
sys.exit(0)
EOF

# Mock GPU preflight (exit 0)
cat > "$MOCK_DIR/mock_gpu_preflight.py" << 'EOF'
import sys
print("  [MOCK] GPU preflight: PASS")
sys.exit(0)
EOF

# Mock trainer (controlled by env vars)
cat > "$MOCK_DIR/mock_trainer.py" << 'EOF'
import os, sys, time
import torch

exit_code = int(os.environ.get('MOCK_TRAIN_EXIT', '0'))
step = int(os.environ.get('MOCK_TRAIN_STEP', '225'))
sleep_s = float(os.environ.get('MOCK_TRAIN_SLEEP', '0'))

if sleep_s > 0:
    time.sleep(sleep_s)

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/mock_ckpt.pt'
if exit_code != 1:  # Don't save checkpoint on NaN/Inf
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({
        'model': {'dummy': torch.zeros(1)},
        'step': step,
        'status': 'OK' if exit_code == 0 else 'TIMEOUT_PARTIAL',
    }, ckpt_path)
    print(f"  [MOCK] Trainer: saved checkpoint (step={step}, exit={exit_code})")
else:
    print(f"  [MOCK] Trainer: NaN/Inf (exit={exit_code}, no checkpoint saved)")
sys.exit(exit_code)
EOF

# Mock NIAH eval (writes a marker file)
cat > "$MOCK_DIR/mock_niah.py" << 'EOF'
import sys, os
# Parse the --out argument
out = None
for i, arg in enumerate(sys.argv):
    if arg == '--out' and i + 1 < len(sys.argv):
        out = sys.argv[i + 1]
if out:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write('{"accuracy": 0.5, "mock": true}')
    print(f"  [MOCK] NIAH eval: wrote {out}")
sys.exit(0)
EOF

# Mock needle test eval (writes a marker file)
cat > "$MOCK_DIR/mock_eval.py" << 'EOF'
import sys, os
# The second argument is the output path
out = sys.argv[2] if len(sys.argv) > 2 else '/tmp/mock_eval_out.json'
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w') as f:
    f.write('{"accuracy": 0.5, "mock": true}')
print(f"  [MOCK] Needle test eval: wrote {out}")
sys.exit(0)
EOF

echo "  Mock scripts created."

# ---- 2. Create a modified copy of the orchestration script ----
ORIG_SCRIPT="experiments/07_needle_ft/scripts/run_needle_ft.sh"
MOD_SCRIPT="$TEST_DIR/run_needle_ft_modified.sh"

# Replace the actual commands with mock commands AND fix the cd /workspace
sed -e "s|^cd /workspace$|cd $TEST_DIR|" \
    -e "s|python3 experiments/07_needle_ft/scripts/preflight_check.py|python3 $MOCK_DIR/mock_preflight.py|g" \
    -e "s|python3 experiments/07_needle_ft/scripts/generate_needle_data.py|python3 $MOCK_DIR/mock_generate.py|g" \
    -e "s|python3 experiments/07_needle_ft/scripts/train_needle_ft.py|python3 $MOCK_DIR/mock_trainer.py|g" \
    -e "s|python3 src/eval/niah.py|python3 $MOCK_DIR/mock_niah.py|g" \
    -e "s|python3 experiments/07_needle_ft/scripts/eval_needle_test.py|python3 $MOCK_DIR/mock_eval.py|g" \
    "$ORIG_SCRIPT" > "$MOD_SCRIPT"

# Replace the GPU preflight (multi-line python -c block) with a mock command
# Use python with a line-by-line state machine (more robust than regex for multi-line)
export MOCK_DIR MOD_SCRIPT
python3 << 'PYEOF'
import os
mock_dir = os.environ.get('MOCK_DIR', '')
mod_script = os.environ.get('MOD_SCRIPT', '')
with open(mod_script) as f:
    lines = f.readlines()
new_lines = []
skip_until_rc = False
for line in lines:
    if 'export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1' in line:
        # Insert the mock command (no tee, to avoid pipefail issues), then skip until the RC check
        new_lines.append(f'python3 {mock_dir}/mock_gpu_preflight.py\n')
        skip_until_rc = True
        continue
    if skip_until_rc:
        if 'RC=${PIPESTATUS[0]}' in line:
            new_lines.append(line)  # Keep the RC check
            skip_until_rc = False
        # Skip all lines in the python -c block
        continue
    new_lines.append(line)
with open(mod_script, 'w') as f:
    f.writelines(new_lines)
PYEOF

echo "  Modified script created: $MOD_SCRIPT"

# ---- 3. Run the scenarios ----
PASS=0
FAIL=0

check() {
    local desc="$1"
    local condition="$2"
    if eval "$condition"; then
        echo "  [PASS] $desc"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] $desc"
        FAIL=$((FAIL + 1))
    fi
}

# Helper: find the latest run directory created by the script
find_run_dir() {
    # The script creates runs/<timestamp>/; find the latest one
    ls -td "$TEST_DIR"/runs/*/ 2>/dev/null | head -1 | sed 's|/$||'
}

# Scenario 1: Trainer exit 0, step=225: evaluations allowed
echo ""
echo "=== Scenario 1: Trainer exit 0, step=225 (evaluations allowed) ==="
export MOCK_TRAIN_EXIT=0
export MOCK_TRAIN_STEP=225
export MOCK_TRAIN_SLEEP=0
sed -e "s|experiments/07_needle_ft/runs/|${TEST_DIR}/runs/|" \
    -e "s|TS=\$(date -u +%Y%m%d_%H%M%S)|TS=scenario1|" \
    "$MOD_SCRIPT" > "$TEST_DIR/run_test1.sh"
bash "$TEST_DIR/run_test1.sh" > "$TEST_DIR/test1.log" 2>&1
RC1=$?
RUN_DIR_1=$(find_run_dir)
echo "  Exit code: $RC1"
echo "  Status: $(cat $RUN_DIR_1/status.txt 2>/dev/null || echo 'N/A')"
check "Scenario 1: exit code 0" "[ $RC1 -eq 0 ]"
check "Scenario 1: status is TRAIN_COMPLETE" "grep -q 'TRAIN_COMPLETE' $RUN_DIR_1/status.txt 2>/dev/null"
check "Scenario 1: niah_base.json exists" "[ -f $RUN_DIR_1/results/niah_base.json ]"
check "Scenario 1: niah_finetuned.json exists" "[ -f $RUN_DIR_1/results/niah_finetuned.json ]"
check "Scenario 1: needle_test_base.json exists" "[ -f $RUN_DIR_1/results/needle_test_base.json ]"
check "Scenario 1: needle_test_finetuned.json exists" "[ -f $RUN_DIR_1/results/needle_test_finetuned.json ]"

# Scenario 2: Trainer exit 3, step<225: all evaluations skipped
echo ""
echo "=== Scenario 2: Trainer exit 3, step=100 (evaluations skipped) ==="
export MOCK_TRAIN_EXIT=3
export MOCK_TRAIN_STEP=100
export MOCK_TRAIN_SLEEP=0
sed -e "s|experiments/07_needle_ft/runs/|${TEST_DIR}/runs/|" \
    -e "s|TS=\$(date -u +%Y%m%d_%H%M%S)|TS=test2_$(date +%s)|" \
    "$MOD_SCRIPT" > "$TEST_DIR/run_test2.sh"
bash "$TEST_DIR/run_test2.sh" > "$TEST_DIR/test2.log" 2>&1
RC2=$?
RUN_DIR_2=$(find_run_dir)
echo "  Exit code: $RC2"
echo "  Status: $(cat $RUN_DIR_2/status.txt 2>/dev/null || echo 'N/A')"
check "Scenario 2: exit code 3" "[ $RC2 -eq 3 ]"
check "Scenario 2: status is TRAIN_TIMEOUT_PARTIAL" "grep -q 'TRAIN_TIMEOUT_PARTIAL' $RUN_DIR_2/status.txt 2>/dev/null"
check "Scenario 2: niah_base.json does NOT exist" "[ ! -f $RUN_DIR_2/results/niah_base.json ]"
check "Scenario 2: niah_finetuned.json does NOT exist" "[ ! -f $RUN_DIR_2/results/niah_finetuned.json ]"
check "Scenario 2: needle_test_base.json does NOT exist" "[ ! -f $RUN_DIR_2/results/needle_test_base.json ]"
check "Scenario 2: needle_test_finetuned.json does NOT exist" "[ ! -f $RUN_DIR_2/results/needle_test_finetuned.json ]"

# Scenario 3: Trainer exit 1 (NaN/Inf): evaluations skipped
echo ""
echo "=== Scenario 3: Trainer exit 1 (NaN/Inf, evaluations skipped) ==="
export MOCK_TRAIN_EXIT=1
export MOCK_TRAIN_STEP=0
export MOCK_TRAIN_SLEEP=0
sed -e "s|experiments/07_needle_ft/runs/|${TEST_DIR}/runs/|" \
    -e "s|TS=\$(date -u +%Y%m%d_%H%M%S)|TS=scenario3|" \
    "$MOD_SCRIPT" > "$TEST_DIR/run_test3.sh"
bash "$TEST_DIR/run_test3.sh" > "$TEST_DIR/test3.log" 2>&1
RC3=$?
RUN_DIR_3=$(find_run_dir)
echo "  Exit code: $RC3"
echo "  Status: $(cat $RUN_DIR_3/status.txt 2>/dev/null || echo 'N/A')"
check "Scenario 3: exit code 1" "[ $RC3 -eq 1 ]"
check "Scenario 3: status is TRAIN_NAN_INF" "grep -q 'TRAIN_NAN_INF' $RUN_DIR_3/status.txt 2>/dev/null"
check "Scenario 3: niah_base.json does NOT exist" "[ ! -f $RUN_DIR_3/results/niah_base.json ]"
check "Scenario 3: niah_finetuned.json does NOT exist" "[ ! -f $RUN_DIR_3/results/niah_finetuned.json ]"

# Scenario 4: Elapsed > 4h30m: no subsequent phases start
# Simulate by setting T0 to 5 hours ago
echo ""
echo "=== Scenario 4: Elapsed > 4h30m (no subsequent phases) ==="
export MOCK_TRAIN_EXIT=0
export MOCK_TRAIN_STEP=225
export MOCK_TRAIN_SLEEP=0
# Create a modified script with T0 set to 5 hours ago
sed -e "s|experiments/07_needle_ft/runs/|${TEST_DIR}/runs/|" \
    -e "s|TS=\$(date -u +%Y%m%d_%H%M%S)|TS=scenario4|" \
    -e "s|^T0=.*|T0=\$(( \$(date +%s) - 18000 ))|" \
    "$MOD_SCRIPT" > "$TEST_DIR/run_test4.sh"
bash "$TEST_DIR/run_test4.sh" > "$TEST_DIR/test4.log" 2>&1
RC4=$?
RUN_DIR_4=$(find_run_dir)
echo "  Exit code: $RC4"
echo "  Status: $(cat $RUN_DIR_4/status.txt 2>/dev/null || echo 'N/A')"
check "Scenario 4: niah_base.json does NOT exist (skipped)" "[ ! -f $RUN_DIR_4/results/niah_base.json ]"
check "Scenario 4: niah_finetuned.json does NOT exist (skipped)" "[ ! -f $RUN_DIR_4/results/niah_finetuned.json ]"
check "Scenario 4: needle_test_base.json does NOT exist (skipped)" "[ ! -f $RUN_DIR_4/results/needle_test_base.json ]"
check "Scenario 4: needle_test_finetuned.json does NOT exist (skipped)" "[ ! -f $RUN_DIR_4/results/needle_test_finetuned.json ]"

# Scenario 5: Training ends at 3h: watchdog has only 1h30m remaining
# Simulate by setting T0 to 3 hours ago and training sleep=0
echo ""
echo "=== Scenario 5: Training ends at 3h (watchdog has 1h30m remaining) ==="
export MOCK_TRAIN_EXIT=0
export MOCK_TRAIN_STEP=225
export MOCK_TRAIN_SLEEP=0
# Create a modified script with T0 set to 3 hours ago
sed -e "s|experiments/07_needle_ft/runs/|${TEST_DIR}/runs/|" \
    -e "s|TS=\$(date -u +%Y%m%d_%H%M%S)|TS=scenario5|" \
    -e "s|^T0=.*|T0=\$(( \$(date +%s) - 10800 ))|" \
    "$MOD_SCRIPT" > "$TEST_DIR/run_test5.sh"
bash "$TEST_DIR/run_test5.sh" > "$TEST_DIR/test5.log" 2>&1
RC5=$?
RUN_DIR_5=$(find_run_dir)
echo "  Exit code: $RC5"
echo "  Status: $(cat $RUN_DIR_5/status.txt 2>/dev/null || echo 'N/A')"
# At 3h elapsed, the watchdog limit is 4h30m, so 1h30m remains.
# The evaluations should still run (1h30m is enough for the mock evaluations).
check "Scenario 5: niah_base.json exists (1h30m remaining, evals run)" "[ -f $RUN_DIR_5/results/niah_base.json ]"

# Scenario 6: Final status distinguishes COMPLETE, PARTIAL, FAILED, TIME_LIMIT
echo ""
echo "=== Scenario 6: Final status distinguishes COMPLETE, PARTIAL, FAILED, TIME_LIMIT ==="
check "Scenario 6: Scenario 1 status is TRAIN_COMPLETE" "grep -q 'TRAIN_COMPLETE' $RUN_DIR_1/status.txt 2>/dev/null"
check "Scenario 6: Scenario 2 status is TRAIN_TIMEOUT_PARTIAL" "grep -q 'TRAIN_TIMEOUT_PARTIAL' $RUN_DIR_2/status.txt 2>/dev/null"
check "Scenario 6: Scenario 3 status is TRAIN_NAN_INF" "grep -q 'TRAIN_NAN_INF' $RUN_DIR_3/status.txt 2>/dev/null"

# ---- 4. Cleanup ----
echo ""
echo "=== Cleanup ==="
rm -rf "$TEST_DIR"
echo "  Test directory deleted: $TEST_DIR"

# ---- 5. Final verdict ----
echo ""
echo "=== Test Harness Verdict: $PASS PASS, $FAIL FAIL ==="
if [ $FAIL -gt 0 ]; then
    echo "  RESULT: FAIL — $FAIL test(s) failed"
    exit 1
else
    echo "  RESULT: PASS — all tests passed"
    exit 0
fi
