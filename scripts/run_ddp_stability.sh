#!/usr/bin/env bash
# DDP stability test — 30 min continuous on 2x RX 9060 XT (NOT official training).
# Prereq: both dGPUs fully free (stop the LLM server first).
# Output: logs/ddp_stability_test/ (JSONL + ckpt_mid.pt + SUMMARY.md)
set -e
cd "$(dirname "$0")/.."
docker exec dutai-llm bash -c "cd /workspace && \
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_stability.py 2>&1 | tee -a logs/ddp_stability_test_run.log"
echo "DDP stability test finished. Check: logs/ddp_stability_test/SUMMARY.md"
