#!/usr/bin/env bash
# Master runner — runs all experiment packages in dependency order.
# Usage: bash experiments/run_all.sh [--force]
#   --force: re-run tasks that already PASSED.
#
# Requirements:
#   - Radiance/LLM must be stopped before running (the user manages this).
#   - This script does NOT stop/start Radiance or any other container.
#   - If a task FAILs, the script stops (or the user can continue with --continue).
#   - Each task has its own log (experiment_results/<task>/run.log).
#   - Tasks that already PASSED are skipped (unless --force).
set -uo pipefail

# Check for --force flag
FORCE=0
CONTINUE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --continue) CONTINUE=1 ;;
  esac
done

# Run a single package
run_package() {
  local pkg="$1"
  local pkg_dir="experiments/$pkg"
  if [ ! -f "$pkg_dir/run.sh" ]; then
    echo "ERROR: $pkg_dir/run.sh not found"
    return 1
  fi
  echo ""
  echo "=============================================================="
  echo "Running package: $pkg"
  echo "=============================================================="
  if [ $FORCE -eq 1 ]; then
    # Remove the PASS status to force a re-run
    rm -f "experiment_results/$(basename $pkg)/status.txt"
  fi
  bash "$pkg_dir/run.sh"
  return $?
}

# Run all packages in dependency order
echo "=============================================================="
echo "MASTER RUNNER — LC EXPERIMENTS"
echo "=============================================================="
echo "Note: This script does NOT stop/start Radiance or any other container."
echo "      Stop Radiance/LLM before running this script."
echo ""

# Package 00: Preflight
echo "[1/7] Preflight..."
run_package "00_preflight" || {
  echo "PREFLIGHT FAILED — stopping (fix the issue and re-run)"
  exit 1
}

# Package 01: Dense vs MoE
echo "[2/7] Dense vs MoE..."
run_package "01_dense_moe" || {
  echo "DENSE_MOE FAILED"
  if [ $CONTINUE -eq 1 ]; then
    echo "Continuing (user requested --continue)..."
  else
    echo "Stopping (re-run with --continue to override)"
    exit 1
  fi
}

# Package 02: INT8
echo "[3/7] INT8..."
run_package "02_int8" || {
  echo "INT8 FAILED"
  if [ $CONTINUE -eq 1 ]; then
    echo "Continuing (user requested --continue)..."
  else
    echo "Stopping (re-run with --continue to override)"
    exit 1
  fi
}

# Package 03: NIAH
echo "[4/7] NIAH..."
run_package "03_niah" || {
  echo "NIAH FAILED"
  if [ $CONTINUE -eq 1 ]; then
    echo "Continuing (user requested --continue)..."
  else
    echo "Stopping (re-run with --continue to override)"
    exit 1
  fi
}

# Package 04: Long Context
echo "[5/7] Long Context..."
run_package "04_long_context" || {
  echo "LONG_CONTEXT FAILED"
  if [ $CONTINUE -eq 1 ]; then
    echo "Continuing (user requested --continue)..."
  else
    echo "Stopping (re-run with --continue to override)"
    exit 1
  fi
}

# Package 05: LC Training
echo "[6/7] LC Training..."
run_package "05_lc_training" || {
  echo "LC_TRAINING FAILED"
  if [ $CONTINUE -eq 1 ]; then
    echo "Continuing (user requested --continue)..."
  else
    echo "Stopping (re-run with --continue to override)"
    exit 1
  fi
}

# Package 06: Post-training Evaluation
echo "[7/7] Post-training Evaluation..."
run_package "06_post_eval" || {
  echo "POST_EVAL FAILED"
  if [ $CONTINUE -eq 1 ]; then
    echo "Continuing (user requested --continue)..."
  else
    echo "Stopping (re-run with --continue to override)"
    exit 1
  fi
}

echo ""
echo "=============================================================="
echo "ALL PACKAGES COMPLETE"
echo "=============================================================="
echo "Results: experiment_results/"
echo "  - dense_moe/"
echo "  - int8/"
echo "  - niah/"
echo "  - long_context/"
echo "  - lc_training/"
echo "  - post_eval/"
exit 0
