# FINAL AUDIT ACTION PLAN

Companion to `docs/FINAL_TECHNICAL_AUDIT.md`. Grouped by priority.
**No code was modified during the audit** — these are proposed actions for
the user to approve and apply.

> **Status (final revision):** items 2, 3, 4, 5, 6, 8, 9 were applied in the
> final code revision (fixed-target PPL with quick/official profiles, device-aware
> metadata, utilization relabel, sequential Dense-vs-MoE measurement with
> isolated peak VRAM, per-L peak VRAM reset) and the benchmarks must be rerun
> per `BENCHMARK_RUNBOOK.md`. Item 1 (MoE dispatch optimization) and item 11
> (profiling) were **intentionally deferred**: the task constraints forbid
> out-of-scope optimizations, and the MoE slowness is reported as a plausible
> dispatch effect that has NOT been profiled. Item 7 (FP32 PPL logits) is
> optional and not applied. Item 12 ("KV cache benchmark — no rerun needed")
> is superseded: the KV-cache benchmark is rerun as a 2×2 matrix (backend ×
> cache) to remove the attention-implementation confound.

---

## Must fix before the final report

| # | Action | Finding | Why it blocks the report |
|---|---|---|---|
| 1 | **Fix the MoE expert dispatch** (replace the `moe.py:62-67` Python loop + `nonzero()` with a fused/grouped GEMM that avoids the GPU→CPU sync). Keep the architecture (top-2, softmax gating, aux loss) unchanged. | AUDIT-001 (HIGH) | The current Dense-vs-MoE speed result (MoE 1.46× slower) is an **implementation artifact**, not an architecture property. The report must not present it as "MoE is slower." Either fix the dispatch and rerun, or explicitly label the current result as dispatch-limited. |
| 2 | **Fix the long-context PPL token-set confound** (use the same token set across all L, or explicitly state the confound). | AUDIT-003 (MEDIUM) | The 3.74→3.15 PPL decrease **cannot** be attributed to context usage. The report must not claim "longer context improves the model." |
| 3 | **Fix the `bench_dense_moe.py` metadata** (make `comparison_name`/`fairness_note` device-aware). Do **not** edit the historical JSON. | AUDIT-002 (MEDIUM) | The GPU JSON is mislabeled ("CPU comparison", "GPU not measured"). Future runs must be correct; the historical JSON is kept as-is. |

## Should fix

| # | Action | Finding |
|---|---|---|
| 4 | **Relabel the benchmark utilization field** as a single-forward-pass proxy; cite the training log (25.21/25.25/24.80/24.73%) as the authoritative per-expert value. | AUDIT-004 (MEDIUM) |
| 5 | **Rerun the Dense-vs-MoE benchmark** after the dispatch fix (item 1). | AUDIT-001 |
| 6 | **Rerun the long-context PPL** after the token-set fix (item 2). | AUDIT-003 |
| 7 | **Optionally upcast PPL logits to FP32** for higher accuracy. | AUDIT-005 (LOW) |

## Optional optimization

| # | Action | Finding |
|---|---|---|
| 8 | Reset peak VRAM before each L for per-L measurement. | AUDIT-006 (LOW) |
| 9 | Unload the other model before measuring peak VRAM (Dense-vs-MoE). | AUDIT-007 (LOW) |
| 10 | Add a BF16 MoE numerical-stability test. | AUDIT-008 (LOW) |
| 11 | Profile a single MoE forward (`torch.profiler`) to quantify the sync vs GEMM vs scatter split (read-only; user-run). | §6 (UNDETERMINED split) |

## Do not change

| # | Item | Reason |
|---|---|---|
| 1 | **MoE architecture** (top-2, softmax gating, aux loss, independent experts) | Mathematically correct; no collapse; working router. |
| 2 | **Checkpoint / training config / weights / tokenizer** | Sound; atomic + validated + strict; do not modify. |
| 3 | **Historical benchmark JSONs** (all three) | Keep as history; fix metadata only for future runs. |
| 4 | **KV Cache ON/OFF benchmark** | Reliable, consistent, algorithmically sound — no rerun needed. |
| 5 | **The attention MATH fallback** (`attention.py:112-117`) | Correct; preserves causal semantics. |
| 6 | **The KV-cache `.error.log`** | Historical (first-run failure before the fallback fix); keep as history. |

---

## Suggested execution order

1. Approve + apply the **dispatch fix** (item 1) — implementation-only.
2. Approve + apply the **PPL token-set fix** (item 2) and the **metadata fix**
   (item 3).
3. **Rerun** the Dense-vs-MoE benchmark (item 5) and the long-context PPL
   (item 6) — user-run, single-GPU, per the runbook.
4. Update the report with the rerun results; apply the utilization relabel
   (item 4).
5. Optionally apply the LOW items (7-11).

**Nothing here requires a training run, a config change, or a checkpoint
change.** The only reruns are the two read-only benchmarks (Dense-vs-MoE and
long-context PPL) after the two code fixes.
