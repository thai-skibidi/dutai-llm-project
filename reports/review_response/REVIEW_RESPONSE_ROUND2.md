# REVIEW RESPONSE — ROUND 2 (final pre-pilot fixes)

Date: 2026-11-28. In response to the round-2 review. Scope: **audit +
evidence-based fixes + evidence only. NO GPU pilot, NO fine-tune.** Backups in
`backups/pre_review_fix2_20261128/`.

## Disposition summary

| # | Finding | Disposition |
|---|---|---|
| A | Pilot could mix/overwrite a previous run's log (train.py appends JSONL) + final checkpoint | ✅ **FIXED** — preflight collision check (abort exit 4 if any output path exists; no auto-delete) |
| A | Summary could read a mixed log (wrong speed) | ✅ **FIXED** — preflight guarantees the log is new, so the summary reads exactly ONE run's log |
| A | Wrapper should report the preflight abort distinctly | ✅ **FIXED** — exit 4 → `RESULT=ABORT (exit 4: preflight collision)` |
| B | NIAH: if `build_haystack_ids` returns < `hay_total`, must not mark `fits=True` | ✅ **FIXED** — `haystack_sufficient` + `budget_met` + `prompt_at_tail` checks; insufficient → invalid |
| B | No test for a too-short corpus | ✅ **ADDED** — `test_short_corpus_marked_invalid` (empty corpus → invalid) + `test_large_corpus_budget_met` (15/15 PASS) |
| C | No SHA1 check against the ACTUAL corpus files (only the reconstructed pool) | ✅ **ADDED** — `verify_test_disjoint.py` (read-only; SHA1 of actual train.txt/val.txt vs test.txt) |
| D | Bundle missing `ffn.py`, `rmsnorm.py` | ✅ **ADDED** to `07_model_sources/` |

## A. `lc_pilot.py` — preflight collision check

New `preflight_collision_check()` runs BEFORE `run_training()`. It checks:
- `logs/dense_129m_lc4096_pilot.jsonl`
- `logs/lc_pilot_summary.json`
- `checkpoints/dense_129m_lc4096_pilot_*.pt` (glob)

If ANY exists → **ABORT with exit 4**, printing the existing paths and a clear
reason. It does **NOT** delete, rename, or overwrite any existing file. Only when
ALL output paths are absent does the run proceed — so the summary reads exactly
ONE run's log (train.py appends, but the file is new). The prefix name is
unchanged (`dense_129m_lc4096_pilot`); no official checkpoint is renamed.

**Verified by static test (4 cases):** clean state → pass; existing log /
checkpoint / summary → each ABORT exit 4.

## B. `niah.py` — insufficient-corpus handling

`build_niah_input()` now checks the ACTUAL haystack length:
- `haystack_sufficient = len(hay_ids) >= (hay_before_len + hay_after_len)` — if
  `build_haystack_ids` returns fewer tokens than the budget (e.g. an empty/too
  small corpus), the case is NOT marked `fits=True`.
- `budget_met = (len(seq) == L)` — the context budget is met only if the final
  sequence is exactly L tokens.
- `prompt_at_tail` — the prompt token run must be the tail of seq.
- `run_niah_case` marks `invalid` if any of these fail (or truncation/absent).

**Criteria UNCHANGED** (needle format, prompt, exact-match). New tests:
`test_short_corpus_marked_invalid` (empty corpus → invalid, not scored) and
`test_large_corpus_budget_met` (large corpus → budget met, prompt at tail,
scored). 15/15 NIAH tests PASS.

## C. `verify_test_disjoint.py` — SHA1 vs the ACTUAL corpus files (read-only)

New read-only script that verifies the test split is disjoint from the ACTUAL
on-disk corpus files (`data/corpus/train.txt`, `data/corpus/val.txt`), not just
the pool reconstructed from the raw parquet:
- Splits each file on the document separator "\n\n"; normalizes each fragment
  with the IDENTICAL normalization as the pipeline; SHA1 (utf-8) each.
- **PRIMARY** result: document-sized fragments (≥ 200 chars, matching
  `MIN_DOC_CHARS`). **REFERENCE**: all fragments (includes shared paragraphs).
- Classifies document-sized overlaps via a CONTEXT check: a REAL full-document
  duplicate requires the adjacent (prev, block, next) context to match in both
  files; otherwise it's a shared paragraph.

**Result (read-only run):** 7 document-sized overlaps, ALL classified as
**shared paragraphs** (different surrounding context) — **zero REAL
full-document duplicates** with the actual corpus. (Known limitation: TinyStories
documents contain internal "\n\n" between paragraphs, so the document boundary is
ambiguous; the check is conservative and flags shared paragraphs, which the
context check then rules out as document duplicates.)

## D. Bundle — `ffn.py` + `rmsnorm.py` added to `07_model_sources/`

`ffn.py` (SwiGLU FFN — the dense FFN / MoE expert) and `rmsnorm.py` (RMSNorm,
fp32 for stability) added; index updated.

## Test results (CPU) — 11/11 test files PASS (rc=0)

`test_moe`, `test_moe_aux`, `test_moe_metrics`, `test_quant`, `test_niah` (15),
`test_step_offset`, `test_rope_long_context`, `test_rope_factor2_model`,
`test_ppl_partial_chunk`, `test_lr_schedule`, `test_resume`.
`verify_test_disjoint.py` → PASS (zero real full-document duplicates).

## Remaining / not done (per the handoff protocol)

- **No GPU workload run** (pilot / fine-tune / INT8 VRAM / NIAH on real models).
- **No checkpoint modified** — all fixes are to source/test/report files.
- The 7 shared-paragraph overlaps are a known limitation of the fragment-based
  check (ambiguous document boundary); they are NOT document duplicates (context
  check confirms). The pipeline's document-level check (against the reconstructed
  pool) found 0 full-document duplicates.
