# Next Phase — Read GPU Results & Finalize the Report

> **SUPERSEDED (2026-11-30):** this phase was completed — the three GPU
> benchmarks were run on 2026-11-30 (results in `experiment_results/gpu/`) and
> the report/README were updated with the GPU numbers. Kept for history only;
> the current status is in `docs/PROJECT_AUDIT.md` and `README.md`.

**When to use:** after the user has stopped the LLM and run the three GPU
benchmarks per `docs/GPU_BENCHMARK_RUNBOOK.md`. This is the agent's checklist
for the next round. **Do not run any GPU/CPU benchmark in this phase** — only
read saved results and update documentation.

## 1. Read the GPU results

For each of the three, read the JSON + CSV + log in
`experiment_results/gpu/<name>/` (kv_cache, long_context, dense_moe):
- `kv_cache_benchmark.json` / `.csv` / `.log`
- `long_context_benchmark.json` / `.csv` / `.log`
- `dense_moe_benchmark.json` / `.csv` / `.log`
- Any `<name>_benchmark.error.log` (failure) and
  `experiment_results/gpu/system_monitor/*.log` (resource snapshots).

## 2. Validate completeness & validity

For each benchmark, confirm:
- **Success:** process exited cleanly, all expected `results` entries present,
  no NaN, `greedy_consistent = true` (kv_cache), PPL finite (long_context,
  dense_moe), peak VRAM recorded.
- **Failure / partial:** an `.error.log` exists, or entries are missing, or
  values are NaN/absent. **Classify** each as: success / partial / failed.
- **Do not invent missing numbers.** If a value is absent, mark it `N/A (not
  measured)` and say why.

## 3. CPU vs GPU comparison (with caveats)

- Compare **only under identical conditions** (same checkpoint, tokenizer,
  lengths, batch, max_new, decoding). The GPU runs use BF16 and 3 repeats; the
  CPU runs use FP32 and 1 repeat — **state this caveat**; do not present them
  as directly comparable without noting dtype/repeat differences.
- Compute and report: speedup (GPU vs CPU latency), throughput improvement,
  latency reduction, and the memory trade-off (peak VRAM vs peak RSS).
- **Never** extrapolate a CPU MoE speed result to GPU (the CPU per-expert loop
  is not representative). For Dense vs MoE, keep the fairness caveat
  (different layer counts / token budgets; not a fully equal comparison).
- Keep the **CPU results intact** for side-by-side reference (do not overwrite
  `experiment_results/cpu/`).

## 4. Update the report & docs

- Fill the GPU numbers into `reports/main_report.md` (Results §7, Discussion §9,
  Conclusion §11). Replace the `⏳ GPU pending` markers with the measured values
  **or** an explicit `FAILED — <reason>` / `N/A` if a benchmark did not succeed.
- Regenerate **only** figures that read from the saved JSON/CSV (no model
  forward): `scripts/make_report_figures.py` (or a GPU-specific figure script).
- Sync `README.md` and `docs/PROJECT_AUDIT.md` (status tables → `GPU_BENCHMARKED`
  or `GPU_FAILED`).
- **Do not** claim a 6–8-page IEEE length until the PDF is actually typeset.

## 5. IEEE typeset & PDF (after GPU data is in)

- Convert `reports/main_report.md` to a 6–8 page IEEE-style PDF (e.g., pandoc
  with an IEEE template, or LaTeX). Verify: page count, all tables fit, all
  figures render, references are complete and correct, no fabricated values.
- Only then may the report claim a page count.

## 6. Hard rules for this phase

- No GPU benchmark, no inference, no training, no checkpoint load.
- No overwriting CPU results.
- No inventing missing data.
- Report failures honestly (`FAILED`/`N/A`), never as `PASS`.
