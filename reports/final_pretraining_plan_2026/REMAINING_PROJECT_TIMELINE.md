# REMAINING PROJECT TIMELINE (read-only audit, 2026-11-23; bs6 MEASURED + config APPLIED 2026-11-23)

Labels: **FACT** · **MEASURED** · **ESTIMATE** · **NOT VERIFIED**.

## Phase estimates

| # | Phase | Estimate | Basis |
|---|---|---:|---|
| 1 | **Dense 129M pretraining** (2.58 B, bs6 DDP) | **≈ 43.2 h raw compute (measured bs6 step time 0.741 s/step, ESTIMATE extrapolated from the 18-step pilot) + 3.5 h validation + ~0.23 h checkpoints ≈ 46.9 h (≈ 1.96 d)** | raw compute: 209,952 steps × 0.741 s (MEASURED bs6 pilot 192410); validation 121.8 s MEASURED × 104; checkpoint ~20 s × 42 (ESTIMATE — no isolated measurement) |
| 2 | Dense evaluation (WikiText-2 perplexity + eval suite) | ≈ 0.5 day | ESTIMATE (WT2 files are small: 1.1 MB / 1.25 MB — FACT) |
| 3 | MoE-4 (implementation delta + benchmark + training) | ≈ 1.5–2.5 days | ESTIMATE: MoE code + `moe4.yaml` already exist (FACT — `src/model/moe.py`, config present); benchmark ~0.5 d; training budget TBD (assume ≤ 1 B ≈ 8–15 h at comparable throughput) |
| 4 | MoE-8 (if feasible) | ≈ 1–2 days | ESTIMATE; **first to be cut if time is critical** (per project rule) |
| 5 | Long-context evaluation | ≈ 0.5 day | ESTIMATE (eval-only; note: 2048-context training is NOT VERIFIED — long-context eval may show degradation) |
| 6 | Quantization | ≈ 0.5–1 day | ESTIMATE |
| 7 | Final report | ≈ 1–2 days | ESTIMATE |
| | **Total** | **≈ 7–10 days** | |

## Cut order (if time becomes critical)

1. **Cut MoE-8** (per the explicit project rule — never shorten Dense).
2. Then cut MoE-4 *training* (keep the benchmark).
3. Never shorten the Dense 2.58 B run silently — the 1 B early-stopping gate already provides a data-driven early-exit if validation plateaus after 1 B tokens.

## Key dependencies & risks

- The bs6 pre-check (18-step DDP probe) — **PASSED** (run `gpu-pilot-20261123-192410`: 18/18 steps, peak 12.08 GiB < 13.9 GiB, finite). Phase 1 is gated only on the GPUs being free at launch.
- No swap (0 B) with 7.5 Gi host-RAM headroom — monitor `ram_gb` (MEASURED ~2.5–5.2 GB during runs).
- Disk: 543 GB free (FACT) vs ~7.8 GB steady-state checkpoints — ample.
- RCCL hang stuck-time ~30 min (no explicit timeout in production `setup_ddp`) — monitor per-rank log lag.
- 2048-context behavior NOT VERIFIED — do not silently switch seq_len.
