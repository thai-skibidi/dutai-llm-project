# PROJECT CHANGES — FILE LIST

Note: the project is **NOT a git repository** (verified: `git rev-parse` fails).
This list is reconstructed from the session work log, not from `git status`/`git diff`.

## NEW files created (this work)

| File | Type | In bundle? |
|---|---|---|
| `src/data/make_test_split.py` | script (independent test split + disjointness verify) | ✅ 01 |
| `src/eval/verify_ppl.py` | script (PPL manual cross-check) | ✅ 01 |
| `src/eval/test_ppl.py` | script (independent test PPL) | ✅ 01 |
| `src/eval/quant_ppl.py` | script (INT8 PPL degradation) | ✅ 03 |
| `src/quant/quantize.py` | module (INT8 symmetric per-channel) | ✅ 03 |
| `src/quant/__init__.py` | module (exports) | ✅ 03 |
| `tests/test_quant.py` | tests (8 checks) | ✅ 03 |
| `tests/test_step_offset.py` | tests (5 checks) | ✅ 05 |
| `tests/test_rope_long_context.py` | tests (4 checks) | ✅ 05 |
| `config/dense_129m_lc4096.yaml` | config (15,000-step fine-tune) | ✅ 05 |
| `config/dense_129m_lc4096_pilot.yaml` | config (100-step pilot) | ✅ 05 |
| `scripts/lc_pilot.py` | script (pilot runner) | ✅ 05 |
| `scripts/run_lc_pilot.sh` | script (standalone GPU handoff wrapper) | ✅ 05 |
| `reports/final_pretraining_plan_2026/PPL_LEAKAGE_AUDIT.md` | report | ✅ 01 |
| `reports/final_pretraining_plan_2026/MOE_IMPLEMENTATION_AUDIT.md` | report | ✅ 02 |
| `reports/final_pretraining_plan_2026/QUANTIZATION_RESULTS.md` | report | ✅ 03 |
| `reports/final_pretraining_plan_2026/NIAH_FIX.md` | report | ✅ 04 |
| `data/corpus/test.txt` | data (15,388 docs, 12.91M chars) | ❌ data file |
| `data/corpus/test_manifest.json` | manifest | ✅ 01 |
| `data/tokenized/test.bin` | data (3.13M tokens) | ❌ data file |
| `checkpoints/dense_129m_best_int8.pt` | checkpoint (147.8 MB) | ❌ checkpoint |
| `checkpoints/moe4_best_int8.pt` | checkpoint (132.6 MB) | ❌ checkpoint |

## MODIFIED files (this work)

| File | Change |
|---|---|
| `src/config.py` | Added `step_offset: int = 0` to `TrainConfig` (fine-tune support; default 0 = original behavior) |
| `src/train.py` | Separated `global_step` / `finetune_step`: LR scheduler + total_steps limit use `finetune_step`; log + checkpoint store both; resume restores both; backward compatible (`step_offset=0` → `finetune_step == step`) |
| `src/eval/niah.py` | 4 fixes (RoPE flags, truncation check, needle presence, aggregation) + status distinction (correct/wrong/invalid). **Criteria unchanged.** |
| `tests/test_niah.py` | Extended with 7 new tests (RoPE factor semantics, apply_rope_extension, truncation→invalid, needle presence, status distinction) |

## Files NOT modified (verified intact)

- All original checkpoints (`dense_129m_best.pt`, `moe4_best.pt`, etc.) — **untouched**.
- All original configs (`dense_129m.yaml`, `moe4.yaml`, etc.) — **untouched**.
- MoE implementation (`src/model/moe.py`, `src/model/block.py`) — **untouched** (no real bug found).
