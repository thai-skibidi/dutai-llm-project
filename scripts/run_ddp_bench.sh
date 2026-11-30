#!/usr/bin/env bash
# DDP benchmark — 50 warmup + 300 measured steps on 2x RX 9060 XT.
# Prereq: both dGPUs fully free.
# Output: results/benchmark/ddp_bench_bf16.json (+ .jsonl)
# Compare with single-GPU: results/benchmark/pilot_dense_benchmark_bf16.json
set -e
cd "$(dirname "$0")/.."
docker exec dutai-llm bash -c "cd /workspace && \
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_bench.py 2>&1 | tee -a logs/ddp_bench_run.log"
echo "DDP benchmark finished. Check: results/benchmark/ddp_bench_bf16.json"
