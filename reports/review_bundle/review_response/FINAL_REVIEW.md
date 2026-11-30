# FINAL REVIEW RESPONSE — ROUND 3 (pre-pilot)

Date: 2026-11-28. In response to the round-3 review. Scope: **only the listed
issues; no refactor, no GPU, no pilot, no fine-tune.** Backups in
`backups/pre_review_fix3_20261128/`.

## Findings & modifications

### A. LC pilot wrapper — preflight before any file write (FIXED)

**Finding:** `run_lc_pilot.sh` opened the log with `exec > >(tee "$LOG")` BEFORE
the preflight (truncating an old log); `lc_pilot.py` preflight did not check
`lc_pilot_run.log`, `lc_pilot_result.txt`, or `.pt.tmp`; on collision it wrote
`lc_pilot_result.txt` in `"w"` mode (clobbering an old marker).

**Fix:**
1. **Order redesigned:** the wrapper now runs `python3 scripts/lc_pilot.py
   --preflight` BEFORE opening the log. Only when ALL output paths are absent
   does it open the log (`exec > >(tee "$LOG")`) and start the resource gate.
2. **All 6 output path types checked** (in `preflight_collision_check`):
   `logs/lc_pilot_run.log`, `logs/lc_pilot_result.txt`,
   `logs/lc_pilot_summary.json`, `logs/{prefix}.jsonl`,
   `checkpoints/{prefix}_*.pt`, `checkpoints/{prefix}_*.pt.tmp`.
3. **On collision: only print to the terminal + exit 4.** No file is written,
   deleted, renamed, or overwritten (the result-marker write was removed).
4. **`--preflight` mode** added to `lc_pilot.py` (checks paths, exits 0 clean /
   4 collision, no file writes). The normal mode keeps the preflight as a safety
   net.
5. Prefix unchanged (`dense_129m_lc4096_pilot`).

**Verified (static/mock + real):**
- All 6 collision cases → each aborts exit 4; **no file written on collision**
  (result marker NOT clobbered).
- Real wrapper run with an existing `logs/lc_pilot_run.log`: aborts exit 4, and
  the existing log's md5 is **unchanged** (not truncated).
- Confirmed: no path opens a file in truncate mode before the preflight
  (`mkdir -p logs` creates a dir, not a file; `--preflight` only prints to
  stdout; the log is opened only after the preflight passes).

### B. NIAH — no corpus repetition to fabricate length (FIXED)

**Finding:** `build_haystack_ids()` repeated the corpus when it was shorter than
`target_len * 4`, so every non-empty corpus could be repeated to fill the budget.

**Fix:**
1. **Removed the repetition.** The window is bounded by the corpus length; a
   short corpus yields FEWER tokens than `target_len`.
2. The caller checks `haystack_sufficient` (actual `len(hay_ids) >= budget`);
   an insufficient corpus → `haystack_sufficient=False` → case `invalid`.
3. **Criteria unchanged** (needle format, prompt, target depth, exact-match).

**New tests (CPU):** `test_short_corpus_marked_invalid` (empty corpus → invalid),
`test_short_nonempty_corpus_marked_invalid` (short non-empty corpus → invalid,
haystack = actual corpus tokens, NOT a repeated 512), `test_large_corpus_budget_met`
(sufficient corpus → valid). 16/16 NIAH tests PASS.

### C. Data leakage — corrected interpretation (FIXED)

**Finding:** `verify_test_disjoint.py` used a fragment context check to claim
"zero full-document duplicates" with the actual text files — overstated, because
the document boundary is ambiguous (docs contain internal "\n\n").

**Fix:**
1. The script no longer claims the text-file check proves zero full-document
   duplicates. It is now labeled a **SUPPLEMENTARY overlap scan** (INFORMATIONAL,
   exit 0).
2. The **raw-parquet pipeline (make_test_split.py)** is stated as the **PRIMARY
   evidence** for zero full-document duplicates (0 after filtering 6,601
   exact-duplicate docs).
3. The 7 document-sized fragment overlaps are reported as **inconclusive at the
   document level** (shared-paragraph vs full-document cannot be proven from the
   fragment context check).
4. No corpus file was modified (read-only). No new numbers were created.

### D. Review bundle synced (v3)

`REVIEW_BUNDLE_INDEX.md` updated to v3; NIAH check count synced (16); the
round-3 fixes reflected. No checkpoint or large dataset in the ZIP.

## Tests actually run (CPU / static / mock)

| Test | Result |
|---|---|
| `test_moe`, `test_moe_aux`, `test_moe_metrics` | ✅ PASS |
| `test_quant` (8 checks) | ✅ PASS |
| `test_niah` (16 checks) | ✅ PASS |
| `test_step_offset` (5) | ✅ PASS |
| `test_rope_long_context` (4) | ✅ PASS |
| `test_rope_factor2_model` (4) | ✅ PASS |
| `test_ppl_partial_chunk` (2) | ✅ PASS |
| `test_lr_schedule`, `test_resume` (regression) | ✅ PASS |
| `verify_test_disjoint.py` (read-only) | ✅ INFORMATIONAL (7 doc-sized fragment overlaps; inconclusive at doc level) |
| `lc_pilot.py --preflight` (6 collision cases + no-write) | ✅ verified |
| `run_lc_pilot.sh` (real run, existing log) | ✅ abort exit 4, log md5 unchanged |
| `bash -n run_lc_pilot.sh` + `ast.parse` (all modified .py) | ✅ syntax OK |

**11/11 test files PASS (rc=0).** No GPU workload run.

## Remaining limitations (honest)

- **NIAH on the real models** (Dense / MoE / Dense-LC4096) — not yet run (GPU;
  pending explicit approval + Radiance handoff).
- **INT8 VRAM / throughput** — not measured (no vram-resident runtime; storage-only
  only). No VRAM/throughput benefit claimed.
- **Data-leakage text-file scan** — supplementary only (ambiguous document
  boundary); the raw-parquet pipeline is the primary evidence. The 7 fragment
  overlaps are inconclusive at the document level.
- **LC pilot / 15,000-step fine-tune** — NOT run (pending explicit approval).

## Confirmation: pilot wrapper does NOT overwrite old output

- Preflight checks ALL 6 output path types BEFORE the log is opened.
- On collision: only print to terminal + exit 4; **no file is written, deleted,
  renamed, or overwritten** (verified: no-write-on-collision; existing log md5
  unchanged after a real wrapper run).
- The log is opened (`exec > >(tee "$LOG")`) ONLY after the preflight passes.
