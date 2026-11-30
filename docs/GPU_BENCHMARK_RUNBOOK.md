# GPU Benchmark Runbook

**Purpose:** step-by-step manual GPU benchmarks to run **after** you stop the
running LLM. All three scripts are device-aware, syntax-checked, CLI-verified
(`--help`), and logic-tested on CPU. **No GPU benchmark was run during the
preparation phase; one BF16 smoke attempt failed immediately.** You control the
timing of the GPU run — nothing here auto-stops or restarts any service.

> **Hardware:** 2× AMD Radeon RX 9060 XT 16 GB (gfx1200, ROCm 10.2, PyTorch
> 2.15.0+rocm10.2.0) + 1 integrated GPU (RAPHAEL, not used). 16 GB system RAM.
> **Single-GPU** runs are the reproducible default; do not enable dual-GPU
> unless a script explicitly supports it (none do here).

---

## 0. Prerequisites (do this first)

1. **Stop the LLM container** (you decide when). The LLM currently holds ~96%
   VRAM on both RX 9060 XT cards.
2. **Confirm the GPUs are free** before each benchmark:
   ```bash
   docker exec dutai-llm bash -c "bash scripts/monitor_gpu_benchmark.sh"
   ```
   **Go condition:** the target GPU shows low `VRAM%` (ideally < 10%) and low
   `GPU%`, and **no foreign process** is listed under "Processes using the GPU".
   **Stop condition:** if VRAM% is still high or a process is holding the GPU,
   **do not run** — resolve the resource conflict first.
3. **Confirm system RAM** is adequate (≥ 4 GB available) — the model is loaded
   to CPU first, then moved to GPU.
4. **Do not** modify driver/kernel/ROCm/PyTorch. **Do not** kill processes
   yourself on error — report the error and decide.
5. **GPU selection:** the scripts use the default CUDA device (card 0). To run
   on a specific card, prefix the command with `CUDA_VISIBLE_DEVICES=<n>`
   (e.g. `CUDA_VISIBLE_DEVICES=1 python3 ...`). Single-GPU is the reproducible
   default; do not enable dual-GPU (the scripts do not support it).

**Required checkpoints/configs (all present, verified):**
| Item | Path |
|---|---|
| KV Cache / Long Context checkpoint | `checkpoints/dense_129m_lc4096_final.pt` |
| KV Cache / Long Context config | `config/dense_129m_lc4096.yaml` |
| Dense checkpoint (Dense vs MoE) | `checkpoints/dense_129m_best.pt` |
| Dense config | `config/dense_129m.yaml` |
| MoE-4 checkpoint | `checkpoints/moe4_best.pt` |
| MoE-4 config | `config/moe4.yaml` |
| Tokenizer | `data/tokenizer/tokenizer.json` |
| Val corpus (PPL/prompts) | `data/corpus/val.txt` |

**Output isolation:** each GPU run writes to `experiment_results/gpu/<name>/`
(via `--out`), **never** to `experiment_results/cpu/`. CPU results are preserved.

---

## 1. Benchmark 1 — KV Cache ON/OFF

```bash
docker exec dutai-llm bash -c "cd /workspace && \
  python3 src/eval/bench_kv_cache.py --device cuda \
  --lengths 128 512 1024 2048 --max-new 16 --repeats 3 \
  --out experiment_results/gpu/kv_cache"
```
- **Checkpoint/config:** `dense_129m_lc4096_final.pt` / `dense_129m_lc4096.yaml` (BF16)
- **Config:** batch=1, max_new=16, 1 warmup (not timed) + 3 timed repeats, greedy
- **Lengths:** 128, 512, 1024, 2048 (≤ max_context 4096 — safe)
- **Output:** `experiment_results/gpu/kv_cache/kv_cache_benchmark.{json,csv,log}`
  (+ `kv_cache_benchmark.error.log` on failure)
- **Metrics:** TTFT (incl. prefill), TPOT, prefill/decode/total time, tok/s,
  `peak_vram_allocated_gb` / `peak_vram_reserved_gb`, `greedy_consistent`
- **PASS criteria:** ON < OFF latency for all L; `greedy_consistent = true` for
  all; no NaN; process exits cleanly and VRAM drops back to baseline.
- **Sync:** `torch.cuda.synchronize()` before/after every timed region (built-in).

## 2. Benchmark 2 — Long Context

```bash
docker exec dutai-llm bash -c "cd /workspace && \
  python3 src/eval/bench_long_context.py --device cuda \
  --lengths 512 1024 2048 4096 --max-new 16 --repeats 3 --ppl-samples 4 \
  --out experiment_results/gpu/long_context"
```
- **Checkpoint/config:** `dense_129m_lc4096_final.pt` / `dense_129m_lc4096.yaml` (BF16, RoPE ext ×2)
- **Config:** batch=1, max_new=16, 1 warmup + 3 repeats, 4 PPL samples (same protocol as CPU for comparability)
- **Lengths:** 512, 1024, 2048, 4096 — **do not exceed 4096** (the verified safe max_context)
- **Output:** `experiment_results/gpu/long_context/long_context_benchmark.{json,csv,log}`
- **Metrics:** PPL by L (4-window sampled, `exp(mean_loss)`), prefill latency,
  generation latency (KV cache ON), tok/s, peak VRAM
- **PASS criteria:** PPL finite for all L; 4096 prefill succeeds (no OOM);
  process exits cleanly and VRAM drops to baseline.

## 3. Benchmark 3 — Dense vs MoE

```bash
docker exec dutai-llm bash -c "cd /workspace && \
  python3 src/eval/bench_dense_moe.py --device cuda \
  --max-new 16 --repeats 3 --ppl-samples 4 --seq-len 512 \
  --out experiment_results/gpu/dense_moe"
```
- **Checkpoints:** `dense_129m_best.pt` (Dense) + `moe4_best.pt` (MoE-4) — same as the CPU run
- **Config:** batch=1, max_new=16, 1 warmup + 3 repeats (INTERLEAVED), 4 PPL samples, seq_len=512 (BF16)
- **Output:** `experiment_results/gpu/dense_moe/dense_moe_benchmark.{json,csv,log}`
- **Metrics:** params, PPL (same data), inference latency/tok-s (interleaved),
  peak VRAM per model, MoE aux loss + per-expert utilization
- **PASS criteria:** both models load and run; PPL finite; interleaved (no
  warm/cold bias); process exits cleanly and VRAM drops to baseline.
- **Fairness note:** Dense (12L, 1.57B tok) vs MoE-4 (8L, 1.13B tok) — different
  layer counts and token budgets; identical inference conditions, but **not a
  fully equal comparison**. No CPU→GPU speed inference is made.

---

## 4. After EACH benchmark (post-check)

```bash
docker exec dutai-llm bash -c "bash scripts/monitor_gpu_benchmark.sh"
```
1. Confirm the benchmark **process has exited** (no Python/benchmark process in
   the GPU process list).
2. Confirm **VRAM% dropped to baseline** (resource released).
3. Confirm the **output files** exist in `experiment_results/gpu/<name>/`.
4. Record the **peak VRAM** from the JSON before starting the next benchmark.
5. If the benchmark **failed**: read `experiment_results/gpu/<name>/<name>_benchmark.error.log`,
   **do not** kill anything — report the error and decide.

## 5. Safe-stop conditions (abort and do not continue if)

- A foreign process is holding the target GPU, or VRAM% stays high after the
  LLM is stopped.
- System available RAM < 4 GB before a run.
- A benchmark does not exit, or VRAM does not drop after it exits.
- Any OOM / NaN / crash — stop, read the error log, and decide.

## 6. Monitoring

```bash
# single snapshot
docker exec dutai-llm bash -c "bash scripts/monitor_gpu_benchmark.sh"
# continuous (every 5 s), saved to the system_monitor output dir
docker exec dutai-llm bash -c "bash scripts/monitor_gpu_benchmark.sh --watch 5 --save experiment_results/gpu/system_monitor"
```
Reports: system RAM (total/used/available), per-GPU VRAM%/GPU%/temp/power/
clocks, GPU product names, and GPU-using processes. **Read-only** — it creates
no GPU workload.

## 7. What the result JSONs contain (for the next phase)

Each GPU JSON includes: `device`, `dtype`, checkpoint(s), `config` (actual model
config used), `gpu_name`, `torch_version`, `rocm_version`, `python_version`,
peak VRAM, latency/throughput, PPL (where applicable), `timestamp`, and the
per-case `results`. On failure, an `.error.log` is written to the same output
dir. These are read in the next phase to finalize the report.
