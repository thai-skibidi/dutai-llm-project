# DUT AI LLM — Capstone Demo (unified terminal demo)

One entry point, four modes, interactive prompt loop. Models stay loaded in
memory between prompts (no reload per prompt). All metrics are measured **live**
on the machine that runs the demo; recorded evidence is always labeled
"recorded" with its source file. Results are saved to `demo/results/`
(JSON per prompt + CSV per mode) — historical benchmarks in
`experiment_results/` are never touched.

```
demo/
  run_demo.py            # entry point: menu + 4 interactive modes
  demo_core.py           # model sessions, live metrics, context/quant helpers, results
  prompts.json           # prepared prompts (used by the old CLI; kept for reference)
  README.md              # this file
  presentation_script.md # short live-demo sequence for the capstone presentation
  results/               # runtime output (created on first save)
```

## The 4 commands

```bash
python3 demo/run_demo.py                # menu (default mode: Dense vs MoE-4)
python3 demo/run_demo.py --mode kv      # KV cache ON/OFF (Dense 129M)
python3 demo/run_demo.py --mode context # long context / RoPE (LC4096, 4096 ctx)
python3 demo/run_demo.py --mode quant   # INT8 storage-only quantization (Dense 129M)
```

Options (all optional, sensible defaults for a presentation):
`--max-new N` (default 64) · `--temperature T` (default: greedy) · `--top-k K` ·
`--top-p P` · `--device auto|cuda|cpu` (default auto) · `--seed N` · `--no-eos` ·
`--no-ttft`.

In-loop commands (any mode): `help` · `exit`/`quit` (back to the menu / exit) ·
empty line (re-prompt).

## Prerequisites

- **Option A — Docker (recommended, the environment used for all reported results):**
  container `dutai-llm` from image
  `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`
  (PyTorch 2.15.0+rocm10.2.0, Python 3.12.3), project mounted at `/workspace`.
  If the container is stopped: `docker start dutai-llm`.
- **Option B — CPU-only (no GPU):** root `README.md`, section "Yêu cầu & cài đặt"
  (install CPU torch + `pip install -r requirements.txt`), then run with
  `--device cpu` (VRAM metrics show "n/a (CPU)").

## Checkpoint placement (local only, NOT in Git)

| Mode | Required checkpoints (default paths) |
|---|---|
| 1. Dense vs MoE-4 | `checkpoints/dense_129m_best.pt` + `checkpoints/moe4_best.pt` |
| 2. KV cache | `checkpoints/dense_129m_best.pt` |
| 3. Long context | `checkpoints/dense_129m_lc4096_final.pt` |
| 4. Quantization | `checkpoints/dense_129m_best.pt` + `checkpoints/dense_129m_best_int8.pt` |
| all | `data/tokenizer/tokenizer.json` (in the repo) |

Missing checkpoint → clear error naming the exact path; the demo never
silently substitutes another model.

## Mode flows

**1. Dense vs MoE-4 (default).** Loads both models (both stay resident; VRAM
deltas are per-model working sets, and the output says so). Each prompt is run
through both models with the same settings; per-model metrics + a comparison
table (faster model, throughput/time/VRAM differences). The banner states the
fairness caveat: different layer counts (12 vs 8) and param counts — a
fair-condition comparison, not a fully equal one.

**2. KV cache.** One model (Dense 129M); each prompt is run with cache ON and
OFF (one untimed warmup first). Prints per-run metrics (TTFT, total, decode,
throughput), the live speedup **only when both runs generated the same token
count** (otherwise the ratio is labeled "reference only, NOT a fair
comparison"), the computed pre-allocated cache size, and the explanation
(OFF recomputes attention over the full history each step; ON computes only
the new token's K/V). Sampling caveat: the two code paths differ numerically,
so sampled outputs may diverge.

**3. Long context / RoPE.** Loads LC4096 (RoPE base-frequency scaling
θ' = θ × 2 + long-context fine-tuning; trained context 4096 — the banner
explicitly says NOT 8192). Enter your own text, a target length (e.g. `1024`
→ synthetic context of that length, clearly labeled synthetic padding), or
`needle` (simple recall probe at head/middle/tail — explicitly NOT the
project's NIAH benchmark). Prompt length + max_new beyond the trained context
→ warning, never truncation.

**4. Quantization / model efficiency.** Loads the FP dense model and the INT8
checkpoint (dequantized via the project's `src/quant/quantize.py`). Prints the
live size measurement (FP state dict vs INT8 payload + ratio), the recorded
2026-11-28 evidence (PPL delta, output error — labeled recorded), and the
storage-vs-compute facts: this mode is **storage-only** (int8 → dequantize →
bf16/fp32 inference); **no INT8 compute speedup** (no INT8 GEMM kernel on
gfx1200 / ROCm 10.2); **FP8 is not implemented**. Each prompt runs both
models; outputs may differ due to quantization error.

## Metrics (all live)

- Prompt tokens, generated tokens, TTFT (1-token run: prefill + first decode
  step), total time, decode time, overall + decode throughput.
- Peak working VRAM: `reset_peak_memory_stats` + `max_memory_allocated` delta
  around each run (on GPU; "n/a (CPU)" otherwise). In mode 1 both models stay
  resident, so the delta is the run's working set and the baseline includes the
  other model — the output states this.
- KV cache size: computed exactly from the pre-allocation
  (2 × layers × KV heads × positions × head_dim × dtype size).
- Quantization sizes: live `measure_size` of the state dicts.
- Not measured (and not claimed): end-to-end "quality" scores — the demo does
  not fabricate PPL/benchmark numbers; recorded evidence is always labeled with
  its date and source file.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ERROR: checkpoint not found: ...` | Place the checkpoint at the printed path (see table above). No silent substitution. |
| `ERROR: checkpoint ... missing key 'model'` | File is not a project training checkpoint (wrong file / INT8 variant in a non-quant mode). |
| `ERROR: --device cuda requested but no CUDA device is available` | Use `--device cpu` or check the ROCm container/GPU. |
| `[error] ...CUDA error: no kernel image is available...` | GPU kernel failure on this device (see the MoE gfx1200 investigation, 2026-12-01). Try `--device cpu`, another GPU index, or restart the container. |
| `[warn] prompt (...) + max_new (...) exceeds ...` | Reduce `--max-new` or shorten the prompt (dense: 2048, lc4096: 4096). The prompt is never truncated. |
| `TypeError: isfinite(): argument 'input' ... must be Tensor, not float` | `--temperature` hits a one-line bug in `src/generate.py:31` in this torch build (greedy is unaffected). Omit `--temperature`, or apply the fix: `torch.isfinite(temperature)` → `math.isfinite(temperature)`. |
| Very slow generation | Normal on CPU (fp32, 129M model). Reduce `--max-new` (e.g. 32) or run on the GPU container. |
| OOM on GPU | Reduce `--max-new` / prompt length; the 16 GB card comfortably fits these models in bf16 for prompts ≤ ~2k tokens. |

## Verification status (honesty)

- **Statically verified (this round):** `py_compile` of `run_demo.py` /
  `demo_core.py`; `tests/test_demo.py` (12 tests, CPU, synthetic models — no
  real checkpoint loaded, no GPU); regression `tests/test_generate.py`,
  `tests/test_model.py`, `tests/test_moe.py` (19 tests) still pass.
- **Not live-tested in this round (by task boundary — no inference allowed):**
  the four modes themselves. Before the presentation, run command 1 once to
  confirm the live path.
- **Known open issue:** `--temperature <float>` crashes in this torch build
  (`src/generate.py:31` — `torch.isfinite` requires a Tensor); one-line fix in
  `src/` (needs approval — outside the demo/ scope).
