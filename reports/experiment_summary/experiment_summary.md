# Experiment Summary

> **SUPERSEDED (2026-11-30).** This summary predates the current goal's
> benchmarks. For authoritative, current results see reports/main_report.md and
> the per-benchmark JSONs under experiment_results/cpu/. Rows below are updated
> only where the prior state was misleading; the full current picture is in the
> main report.

| Experiment | Status | Details |
|---|---|---|
| Dense vs MoE4 | SUPERSEDED | Superseded by the fair CPU re-benchmark (experiment_results/cpu/dense_moe/): sampled PPL 3.8423 (Dense) vs 4.0513 (MoE-4), +5.44% |
| Baseline Test PPL | NOT RUN | No result file found |
| LC4096 Test PPL | PASS | TinyStories Test PPL = 3.480 |
| NIAH baseline | PASS | accuracy=0.0, n=20, correct=0, wrong=20 |
| NIAH post-SFT | SUPERSEDED | Superseded by Needle-FT v2 (official): Track B 378/400 = 94.5% sample-level, 17/20 = 85% code-level |
| Long-context benchmark | SUPERSEDED | Superseded by the CPU long-context benchmark (experiment_results/cpu/long_context/): 4-window sampled PPL 3.1505 (L=4096) to 3.7498 (L=512) |
| Baseline INT8 | PASS | Weight-tensor payload compression (NOT INT8 inference acceleration) |
| LC4096 INT8 | SUPERSEDED | Superseded: LC4096 INT8 completed (checkpoints/dense_129m_lc4096_final_int8.pt), 4.0x payload, PPL +0.023% on 8192 test tokens |
| SFT training | NOT RUN | SFT checkpoint not yet created (out of scope: no retraining) |
| Post-evaluation | STALE | Prior run exited code 2; not part of the current verified results |

## Notes

- INT8: weight-tensor payload compression (NOT INT8 inference acceleration; no
  INT8 GEMM on gfx1200, no compute-speedup or VRAM-resident claim).
- NIAH: 0/20 on the baseline (model capability limit, not a benchmark bug);
  Needle-FT v2 (official) reaches 94.5% sample-level / 85% code-level.
- PPL values in the main report are corrected from a base-2 (2**mean_loss)
  error to natural-log (exp(mean_loss)); legacy values preserved in
  experiment_results/cpu/*/*.legacy.
