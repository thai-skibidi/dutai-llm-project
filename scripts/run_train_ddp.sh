#!/usr/bin/env bash
# Launch DDP training on the 2 RX 9060 XT (iGPU excluded via HIP_VISIBLE_DEVICES).
# Usage: ./scripts/run_train_ddp.sh <dense|moe4|moe8>
#
# FAIR COMPARISON NOTE: global batch = local batch x world size (2).
# When comparing throughput vs the single-GPU baseline, compare PER-GPU tokens/s
# and record the global batch size — do not silently double the batch.
set -e
cd "$(dirname "$0")/.."
CFG=${1:-dense}
docker exec -d dutai-llm bash -c "cd /workspace && \
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 src/train.py --config config/$CFG.yaml 2>&1 | tee -a logs/train_${CFG}_ddp.log"
echo "DDP training $CFG started in background (logs/train_${CFG}_ddp.log)"
echo "  GPUs: 2x RX 9060 XT (iGPU excluded), global batch = 2x local batch"
