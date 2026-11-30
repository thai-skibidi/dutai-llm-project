# FIXES APPLIED — BEFORE / AFTER

Date: 2026-11-28. Backups of all modified files are in
`backups/pre_review_fix_20261128/`. Only the minimal changes were made (no
refactor).

## A. `scripts/lc_pilot.py`

**A1. `_config_name` unset → prefix "run".**
- BEFORE: `mcfg, tcfg = load_config(CONFIG)` then `run_training(...)` — `train.py`
  used `getattr(tcfg, "_config_name", "run")`, so log/ckpt prefix was `run`.
- AFTER: `tcfg._config_name = os.path.basename(CONFIG)` (=
  `dense_129m_lc4096_pilot.yaml`) set before `run_training()`, and the log is
  parsed from the ACTUAL prefix (`logs/{prefix}.jsonl`), not a hardcoded name.

**A2. `pilot_steps` counted log records (10), not training steps (100).**
- BEFORE: `"pilot_steps": len(step_times)` (10 log records for log_interval=10).
- AFTER: `"pilot_steps": res["step"] - tcfg.step_offset` (= 100), plus
  `"n_log_records": len(step_times)` (10) kept separate.

**A3. `avg_s_per_step` semantics.**
- Each logged `step_time_s` is the AVERAGE of the `log_interval` (10) steps in
  that group (`train.py`: `step_time / log_interval`). So `avg_s_per_step` = mean
  of per-group averages — a valid per-step estimate (groups are similar), NOT the
  sum of individual step times. The first group is excluded (compile/warmup
  overhead). Now documented in the summary (`avg_s_per_step_note`).

**A4. Prefix safety.**
- AFTER: asserts the prefix is exactly `dense_129m_lc4096_pilot` and does NOT
  EXACTLY equal any official prefix (`dense_129m`, `dense_129m_lc4096`, `moe4`).
  Being a superset is safe (distinct files; the retention glob
  `"{prefix}_step*.pt"` does not match official files). Verified by static test.

## A. `scripts/run_lc_pilot.sh`

- AFTER: validates `T0/U0/T1/U1` and `AVAIL_RAM` are numeric (`is_num`). If VRAM
  or RAM cannot be read/parsed, it ABORTS with `RESULT=ABORT (VRAM/RAM parse
  failure — resources unverified)` and **exit 3** — it never proceeds when
  resources cannot be verified. Insufficient VRAM still aborts with exit 2.

## B. `src/eval/niah.py` — needle inserted at the target depth

- BEFORE: `seq = (hay_ids + needle_ids + prompt_ids)[:L]` — the needle was ALWAYS
  at the end of the haystack (just before the prompt); `depth` only changed the
  seed, so all depths tested the same (~end) position.
- AFTER: layout `[haystack_before][needle][haystack_after][prompt]`. The needle
  start = `round(depth × L)`; `haystack_after = (L − overhead) − depth×L`. The
  prompt stays LAST. `actual_depth = needle_start / L` (over the FULL context).
  If the needle cannot fit at the target depth (`fits=False`), the case is
  INVALID. `run_niah_case` marks `invalid` when `not fits` or truncated/absent.
- **Criteria UNCHANGED**: needle format, prompt, exact-match.
- New tests: `test_needle_inserted_at_target_depth` (0.1/0.25/0.5/0.75/0.9,
  |actual−target| < 0.02), `test_depth_positions_are_distinct` (positions strictly
  increasing), `test_needle_not_at_end_for_low_depth`. 13/13 PASS.

## C. `reports/.../QUANTIZATION_RESULTS.md` — scope clarified

- Section 3 now distinguishes **tensor payload size** (`sum(element_size × numel)`,
  what `measure_size` computes) from **actual on-disk file size**, and notes the
  ~10x file-size reduction is inflated by the original checkpoint including the
  AdamW optimizer state while the INT8 weight-only checkpoint does not. The
  **4.0x** is the weight-payload compression (fp32 → int8).
- Section 5 now marks **vram-resident as NOT implemented** (no dequant-at-forward
  runtime exists in `src/model/` or `src/generate.py` — verified by search) and
  **int8-compute as NOT available on gfx1200**. An explicit scope statement: only
  **storage-only** INT8 is implemented and measured; **no VRAM reduction or
  throughput benefit is claimed or measured**.

## F. `src/eval/ppl.py` — partial final-chunk weighting

- BEFORE: `total_loss += loss.item() * (seq_len); total_tokens += seq_len` —
  over-weighted the partial last chunk (always used `seq_len`).
- AFTER: `n_tok = chunk.shape[1] - 1; total_loss += loss.item() * n_tok;
  total_tokens += n_tok` — weights each chunk by its ACTUAL length.
- New test `tests/test_ppl_partial_chunk.py`: (n−1) not divisible by seq_len →
  partial chunk weighted by actual length (matches an independent manual
  implementation, total_tokens = n−1); full-chunk case still correct. 2/2 PASS.

## E. `tests/test_rope_factor2_model.py` (NEW)

Verifies a model BUILT with `rope_ext_factor=2.0` in the config (the path the
long-context fine-tune uses): (1) `inv_freq == 1/(theta×2)^(i/half)` exactly
(base scaling, not base theta); (2) forward+backward at 4096 (finite, grads
flow); (3) KV-cache == full recompute under factor 2.0; (4) factor 1.0 keeps the
original behavior (inv_freq = base theta; `apply_rope_extension(1.0)` is a no-op).
4/4 PASS.

## D. Review bundle — sources added (`07_model_sources/`)

`moe.py`, `block.py`, `model.py`, `attention.py`, `rope.py`, `kv_cache.py`,
`generate.py`, `ingest_local.py`, `make_test_split.py`, `manifest.json` — so the
reviewer can directly verify the MoE gating/aux/metrics, the RoPE config
passing, and the test-split pipeline (hash of actual content).
