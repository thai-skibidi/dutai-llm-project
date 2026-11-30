# TEST RESULTS — THIS ROUND (all CPU, no GPU)

Date: 2026-11-28. All tests re-run after the fixes. **11/11 test files PASS
(rc=0).** No GPU workload was run.

## Unit + regression tests

| Test file | Checks | Result |
|---|---|---|
| `tests/test_moe.py` | MoE gating/forward | ✅ PASS |
| `tests/test_moe_aux.py` | aux loss | ✅ PASS |
| `tests/test_moe_metrics.py` | routing metrics | ✅ PASS |
| `tests/test_quant.py` | 8 INT8 checks | ✅ PASS |
| `tests/test_niah.py` | 13 checks (incl. 3 NEW depth tests) | ✅ PASS |
| `tests/test_step_offset.py` | 5 checks (global/finetune step) | ✅ PASS |
| `tests/test_rope_long_context.py` | 4 checks (fwd/bwd 4096/8192, causal, KV, ext-off) | ✅ PASS |
| `tests/test_rope_factor2_model.py` | **4 NEW** (model built with factor 2.0) | ✅ PASS |
| `tests/test_ppl_partial_chunk.py` | **2 NEW** (partial + full chunk weighting) | ✅ PASS |
| `tests/test_lr_schedule.py` | LR schedule (regression after train.py change) | ✅ PASS |
| `tests/test_resume.py` | resume (regression after train.py change) | ✅ PASS |

## New/changed test evidence

- **NIAH depth** (`test_niah.py`): `test_needle_inserted_at_target_depth`
  (0.1/0.25/0.5/0.75/0.9, |actual−target| < 0.02), `test_depth_positions_are_distinct`
  (positions [100, 250, 500, 750, 900] for L=1000 — strictly increasing),
  `test_needle_not_at_end_for_low_depth` (depth 0.1 → actual < 0.2, not at the end).
- **RoPE factor-2.0 model** (`test_rope_factor2_model.py`): a model BUILT with
  `rope_ext_factor=2.0` has `inv_freq == 1/(theta×2)^(i/half)` exactly (base
  scaling, NOT base theta); forward+backward at 4096 (finite, grads flow);
  KV-cache == full recompute under factor 2.0; factor 1.0 keeps the original
  behavior (inv_freq = base theta; `apply_rope_extension(1.0)` is a no-op).
- **PPL partial chunk** (`test_ppl_partial_chunk.py`): n=2600, seq_len=1000 →
  (n−1)=2599, 2599 % 1000 = 599 (partial); total_tokens = 2599 (= n−1, NOT
  3×1000); `compute_ppl` matches an independent manual implementation to < 1e-3.
  Full-chunk case (n=2001, seq_len=1000) still correct.
- **`lc_pilot.py` static verification** (no GPU): `_config_name` set → prefix
  `dense_129m_lc4096_pilot`; prefix safety check passes (not an exact match of any
  official prefix); retention glob does not match official files; `pilot_steps =
  res["step"] − step_offset = 100`; `n_log_records = 10` (distinct from 100).
- **`run_lc_pilot.sh` abort path** (GPUs occupied): parses VRAM (numeric), detects
  0 GB < 12 GB, ABORTS with `RESULT=ABORT (insufficient VRAM)`, **exit 2**. The
  numeric-validation path (exit 3 on parse failure) is in place.

## NOT run (require GPU — pending user handoff; NOT run this round)

- Long-context fine-tune pilot (100 steps).
- NIAH on the real models (Dense / MoE / Dense-LC4096).
- INT8 VRAM / throughput.
- Full-corpus PPL (the 16,384-token independent test PPL and 8,192-token INT8 PPL
  remain **samples**, not full evaluations — see `REVIEW_BUNDLE_INDEX.md`).
