# REVIEW RESPONSE — FINDINGS & DISPOSITION

Date: 2026-11-28. In response to the independent ChatGPT review of
`review_bundle.zip`. Scope: **audit + evidence-based fixes + evidence only. NO
GPU pilot, NO fine-tune** (per the handoff protocol).

## Disposition summary

| # | Finding | Disposition |
|---|---|---|
| A | `lc_pilot.py` prefix bug (`_config_name` unset → prefix "run") | ✅ **FIXED** + verified |
| A | `pilot_steps` counted log records (10), not training steps (100) | ✅ **FIXED** |
| A | `avg_s_per_step` is a group average (10 steps), not a single step | ✅ **DOCUMENTED** (valid estimate; first group excluded) |
| A | Pilot could write to `run_*` / official prefix | ✅ **FIXED** (prefix safety check) |
| A | Wrapper could proceed if VRAM parse failed | ✅ **FIXED** (numeric validation + abort, exit 3) |
| B | NIAH `depth` only affected the seed, not the needle position | ✅ **FIXED** (needle inserted at `depth × L`) |
| C | INT8: no vram-resident runtime; report over-stated scope | ✅ **FIXED** (report now states storage-only only) |
| C | Tensor payload size conflated with file size | ✅ **FIXED** (report now distinguishes; 4.0x payload vs ~10x file) |
| D | Bundle missing MoE/RoPE/KV/pipeline sources | ✅ **ADDED** (07_model_sources) |
| E | No test that a model BUILT with factor 2.0 works at 4096 | ✅ **ADDED** (`test_rope_factor2_model.py`, 4/4 PASS) |
| F | `ppl.py` over-weighted the partial final chunk | ✅ **FIXED** + test added |
| F | Report conflated sample vs full evaluation | ✅ **FIXED** (index + reports now label samples) |

## Verification of the reviewer's technical concerns (evidence)

1. **MoE Top-2 Softmax Gating + aux loss + routing metrics** — confirmed in
   `src/model/moe.py`: `torch.topk(logits, 2)` (L48), Switch-style
   `softmax(topk_vals)` (L49), aux `coef × n_experts × Σ(f_i × P_i)` (L54-58),
   `utilization()`/`routing_entropy()`/`imbalance()` (L82-96). Added to bundle.
2. **`ModelConfig.rope_ext_factor` / `rope_interpolation` passed into RoPE** —
   confirmed in `src/model/attention.py` L34-38 (`RoPE(cfg.head_dim,
   theta=cfg.rope_theta, ext_factor=cfg.rope_ext_factor,
   use_interpolation=cfg.rope_interpolation)`). Added to bundle.
3. **LC training uses RoPE Base-Frequency Scaling factor 2.0** — confirmed by
   `test_rope_factor2_model.py`: a model BUILT with `rope_ext_factor=2.0` in the
   config has `inv_freq == 1/(theta×2)^(i/half)` exactly (not the base-theta
   value), forward/backward at 4096, KV-cache == full recompute. 4/4 PASS.
4. **Independent test split pipeline vs train/val (hash of actual content)** —
   `make_test_split.py` reproduces the train/val pool with the IDENTICAL pipeline
   (normalize, filter <200 chars, sha1 dedup) and checks **sha1 of the actual
   normalized text** (not just document count): test ∩ pool = 0 after filtering
   6,601 exact-duplicate docs. `ingest_local.py` + `manifest.json` added to bundle.

## What was NOT changed (and why)

- **No GPU workload run** (pilot / fine-tune / INT8 VRAM / NIAH on real models) —
  per the handoff protocol; the GPU is occupied and Radiance must not be touched.
- **No checkpoint modified** — all fixes are to source/test/report files; the
  original checkpoints and configs are untouched.
- **MoE implementation** — not modified (no real bug found; the review confirmed
  it is correct).
- **NIAH criteria** — needle format, prompt, and exact-match are UNCHANGED (only
  the needle *position* was fixed to actually test the target depth).
