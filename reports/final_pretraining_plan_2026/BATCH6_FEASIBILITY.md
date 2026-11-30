# BATCH 6 FEASIBILITY (read-only audit, 2026-11-23; bs6 MEASURED 2026-11-23)

Labels: **FACT** · **MEASURED** · **ESTIMATE** · **NOT VERIFIED**.

## Target configuration under audit

2 × RX 9060 XT · local batch **6/GPU** · global batch 12 · seq 1024 · grad-accum 1 · bf16 · gradient checkpointing ON.

## Arithmetic (exact — CORRECTED 2026-11-24)

- Tokens per optimizer step = 6 × 2 × 1 × 1024 = **12,288**
- Steps for 1 B tokens = ceil(1,000,000,000 / 12,288) = **81,381 steps** → final step delivers 1,000,009,728 tokens (9,728 over 1 B)
- Steps for 2.58 B tokens = ceil(2,579,880,960 / 12,288) = **209,952 steps** → final step delivers 2,579,890,176 tokens (9,216 over target)
- Correction note: the earlier "210,044" was an arithmetic error (it would have delivered 2,581,020,672 tokens, 1,139,712 over target); "81,378" was the truncated division (27,136 tokens short of 1 B) — both replaced by the exact ceil values above.

## Throughput — model attribution (important)

- **MEASURED on Dense 129M** (runs 174555 / 173345): DDP bs4 = **14,640 tok/s global** (7,320/GPU, 0.507 s/step); single-GPU bs4 = **7,560 tok/s** (0.51 s/step).
- The 75.5 M model figure (25,068 tok/s, from PRETRAINING_STRATEGY.md) is a **different model** — NOT used here as a fact for the 129 M model.
- **bs6 throughput: MEASURED** (DDP bs6 pilot 2026-11-23, run `gpu-pilot-20261123-192410`, 18/18 steps): steady-state **0.741 s/step** → **≈ 16,600 tok/s global** (12,288 / 0.741 s). The earlier 0.76 s / 16,170 tok/s ESTIMATE is superseded by this measurement.
- Expected duration — **measured bs6 basis (0.741 s/step)**: 1 B ≈ 81,381 × 0.741 s ≈ **16.7 h**; 2.58 B ≈ 209,952 × 0.741 s ≈ **43.2 h**. (For reference, the older measured bs4 basis 14,640 tok/s gives 2.58 B ≈ 48.95 h.) The 43.2 h raw-compute figure is an **ESTIMATE extrapolated from the 18-step pilot step time to the full 209,952-step run — it is NOT a measured full-run duration.**

## VRAM — was batch 6 benchmarked on Dense 129M?

**MEASURED — YES.** DDP bs6 pilot 2026-11-23 (run `gpu-pilot-20261123-192410`, 2× RX 9060 XT, 18/18 steps, PASS):
- **Peak allocated = 12.08 GiB/GPU** (75.9% of 15.92 GiB) — MEASURED, both ranks identical
- **Peak reserved = 12.45 GiB/GPU** (78.2%) — MEASURED, both ranks identical
- No OOM, no NaN/Inf, clean exit (device-wide returned to the 544/550 MB baseline after the run)
- The earlier "NOT VERIFIED — NO" status is superseded by this measurement.

Measured anchors (bf16, grad-ckpt ON, seq 1024, high-water mark of `max_memory_allocated`):
- bs4 (single GPU) = **8.57 GB** (53% of 15.92 GiB) — MEASURED (173345, 182054)
- bs8 (single GPU) = **OOM during backward** at 14.21 GB allocated + 1 GB transient request (550 MB reserved-unallocated; fragmentation contributed) — MEASURED (182054)
- DDP bs4/rank = 9.09 → 10.12 GB (57 → 63%) — MEASURED (174555)
- **DDP bs6/rank = 12.08 GiB allocated / 12.45 GiB reserved (75.9% / 78.2%)** — MEASURED (192410)

The prior linear-fit ESTIMATE (peak ≈ 12.2 GB) is now superseded by the measured 12.08 GiB allocated / 12.45 GiB reserved.

## Safety margin

Audit rule: never select a batch whose (measured or estimated) high-water mark leaves **< 2 GB** of device VRAM. bs6 measured peak reserved 12.45 GiB leaves **3.47 GiB** of headroom (15.92 − 12.45) → **passes the rule on MEASURED data**.

## Verdict & required pre-check

**PASS — SAFE-DECLARED (MEASURED).** The mandatory 18-step DDP bs6 pre-check was run 2026-11-23 (run `gpu-pilot-20261123-192410`) and **PASSED**:

| Criterion | Result |
|---|---|
| Both ranks complete 18 steps | ✅ (both `stop_reason=completed step=18`) |
| Both GPUs < 13.9 GiB allocated | ✅ (12.08 GiB, both) |
| No OOM / NaN/Inf | ✅ (loss 10.51 → 8.04, finite) |
| Optimizer state allocated | ✅ (VRAM 12.08 GiB, `opt.step()` 18×) |
| DDP synchronization | ✅ (world=2, rank0→cuda:0, rank1→cuda:1, both completed together) |

The pre-check is now **satisfied by measurement**; the official run is gated only on the GPUs being free at launch.

No auto-increase to batch 8 (MEASURED OOM) and no auto-decrease to batch 4 — the decision is held at the user's target of 6, now **verified safe by measurement**.
