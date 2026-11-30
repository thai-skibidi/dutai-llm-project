# TEST RESULTS — ACTUAL RUN OUTPUT (all CPU, no GPU)

All tests re-run for this bundle; full output in the per-group `.log` files.

| Test file | Checks | Result | Log |
|---|---|---|---|
| `tests/test_moe.py` | MoE gating/forward | ✅ PASS | 02/moe_tests.log |
| `tests/test_moe_aux.py` | aux loss | ✅ PASS | 02/moe_tests.log |
| `tests/test_moe_metrics.py` | routing metrics | ✅ PASS | 02/moe_tests.log |
| `tests/test_quant.py` | 8 checks (roundtrip, per-channel, save/load, size, determinism, passthrough, zero-row, ckpt pipeline) | ✅ 8/8 PASS | 03/test_quant.log |
| `tests/test_niah.py` | 10 checks (3 existing + 7 new) | ✅ 10/10 PASS | 04/test_niah.log |
| `tests/test_step_offset.py` | 5 checks (LR uses finetune_step, loop limit, ckpt stores both, resume restores both, backward compat) | ✅ 5/5 PASS | 05/test_step_offset.log |
| `tests/test_rope_long_context.py` | 4 checks (fwd/bwd 4096/8192, causal mask, KV cache==full, ext-off==original) | ✅ 4/4 PASS | 05/test_rope_long_context.log |
| `tests/test_lr_schedule.py` | LR schedule (regression after train.py change) | ✅ PASS | (run, not in bundle) |
| `tests/test_resume.py` | resume (regression after train.py change) | ✅ PASS | (run, not in bundle) |

## Evaluation scripts (measured, CPU)

| Script | Result | Log |
|---|---|---|
| `src/eval/verify_ppl.py` | PPL computation verified (chunking, shifted targets, no special tokens, CE matches manual float64 within 4e-05) | 01/(run output in PPL_LEAKAGE_AUDIT.md) |
| `src/data/make_test_split.py` | Independent test split: 15,388 docs, 12.91M chars, **0 document-level overlap** with train/val pool (6,601 exact-dup docs filtered) | 01/make_test_split_verify.log |
| `src/eval/test_ppl.py` | Independent test PPL: **Dense 2.6096, MoE-4 2.7306** (16,384 tokens) | 01/test_ppl.log |
| `src/eval/quant_ppl.py` | INT8 PPL degradation: **Dense +0.020% (2.6393→2.6398), MoE-4 −0.006% (2.7397→2.7396)** (8,192 tokens) | 03/quant_ppl.log |

## NOT yet run (require GPU — pending user handoff)

- NIAH on the real models (Dense / MoE / Dense-LC4096) — GPU.
- Long-context fine-tune pilot (100 steps) — GPU (wrapper `scripts/run_lc_pilot.sh` ready).
- INT8 VRAM / throughput measurement — GPU.
- Dense vs MoE throughput / VRAM re-verification — GPU (earlier measured: Dense 0.741 s/step / 12.08 GB, MoE 0.575 s/step / 10.95 GB).
