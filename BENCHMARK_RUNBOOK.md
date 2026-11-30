# BENCHMARK RUNBOOK

Exact commands to rerun the three benchmarks on the GPU. **You** decide when to
stop the running LLM and run the benchmarks — nothing here auto-stops or
restarts any service.

**Hardware:** 2× AMD Radeon RX 9060 XT 16 GB (gfx1200, ROCm, PyTorch
2.15.0+rocm10.2.0) + 1 integrated GPU (not used). 16 GB system RAM.
**Single-GPU** runs are the reproducible default (default CUDA device 0); use
`CUDA_VISIBLE_DEVICES=<n>` to select a card. Do not enable dual-GPU (the scripts
do not support it).

**Output:** all results are written to timestamped files
(`<benchmark>_<run_id>.json/.csv/.log`) under `experiment_results/<cpu|gpu>/...`,
so prior results are **never overwritten**. Pass `--run-id <id>` to set a
specific run ID.

---

## 0. Prerequisites (do this first)

1. **Stop the LLM container** (you decide when). The LLM holds ~96% VRAM on both
   RX 9060 XT cards.
2. **Confirm the GPUs are free** before each benchmark:
   ```bash
   docker exec dutai-llm bash -c "bash scripts/monitor_gpu_benchmark.sh"
   ```
   **Go condition:** the target GPU shows low `VRAM%` (ideally < 10%) and low
   `GPU%`, and **no foreign process** is listed. **Stop condition:** if VRAM% is
   still high or a process is holding the GPU, **do not run** — resolve the
   resource conflict first.
3. **Confirm system RAM** is adequate (≥ 4 GB available).
4. **Do not** modify driver/kernel/ROCm/PyTorch. **Do not** kill processes on
   error — report the error and decide.

**Required checkpoints/configs (all present, verified):**
| Item | Path |
|---|---|
| KV Cache / Long Context checkpoint | `checkpoints/dense_129m_lc4096_final.pt` |
| KV Cache / Long Context config | `config/dense_129m_lc4096.yaml` |
| Dense checkpoint (Dense vs MoE) | `checkpoints/dense_129m_best.pt` |
| Dense config | `config/dense_129m.yaml` |
| MoE-4 checkpoint | `checkpoints/moe4_best.pt` |
| MoE-4 config | `config/moe4.yaml` |

---

## 1. Benchmark 1 — KV Cache ON/OFF × Attention Backend (2×2 matrix)

Runs all 4 combinations: (Manual, OFF), (Manual, ON), (SDPA, OFF), (SDPA, ON).
Each ON/OFF pair uses the SAME attention backend, so the only difference is the
KV-cache reuse.

```bash
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_kv_cache.py --device cuda --lengths 128 512 1024 2048 --max-new 16 --repeats 3 --backends manual sdpa --out experiment_results/gpu/kv_cache"
```
- **Comparisons:** A(Manual,OFF) vs B(Manual,ON) = KV-cache effect with Manual;
  C(SDPA,OFF) vs D(SDPA,ON) = KV-cache effect with SDPA; A vs C = backend effect
  without cache; B vs D = backend effect with cache.
- **Methodology:** `2x2-matrix-v1` (per-config peak VRAM reset).
- **Output:** `experiment_results/gpu/kv_cache/kv_cache_benchmark_<run_id>.{json,csv,log}`.
- **Post-check:** rerun the monitor; confirm the process exited, VRAM% dropped to
  baseline, and the output files exist. Record the peak VRAM from the JSON.

## 2. Benchmark 2 — Long Context

```bash
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_long_context.py --device cuda --lengths 512 1024 2048 4096 --max-new 16 --repeats 3 --profile official --out experiment_results/gpu/long_context"
```
- **Methodology:** `fixed-target-v1` (same target positions across L; only history
  length varies).
- **Output:** `experiment_results/gpu/long_context/long_context_benchmark_<run_id>.{json,csv,log}`.

## 3. Benchmark 3 — Dense vs MoE (sequential memory measurement)

Each model is loaded, benchmarked (PPL + latency + isolated peak VRAM), and freed
in turn, so the peak VRAM is the isolated per-model footprint (the other model is
NOT resident).

```bash
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_dense_moe.py --device cuda --max-new 16 --repeats 3 --ppl-samples 4 --seq-len 512 --out experiment_results/gpu/dense_moe"
```
- **Methodology:** `sequential-memory-v1` (isolated per-model peak VRAM).
- **Fairness caveat:** Dense (12L, 1.57B tok) vs MoE-4 (8L, 1.13B tok) — NOT a
  fully equal comparison (different layer count and training budget). The MoE
  slowness is a plausible dispatch-implementation effect (not yet profiled).
- **Output:** `experiment_results/gpu/dense_moe/dense_moe_benchmark_<run_id>.{json,csv,log}`.

---

## Rerun without overwriting

- Each run writes to a **timestamped** file by default (no overwrite).
- To set a specific run ID: add `--run-id <id>`.
- To target a specific card: prefix with `CUDA_VISIBLE_DEVICES=<n>`.
- **On error:** read `<benchmark>_<run_id>.error.log` (written to the output
  dir); **do not** kill processes — report the error and decide.

**Suggested order:** KV Cache → Long Context → Dense vs MoE (with a monitor
pre-check and post-check around each).
