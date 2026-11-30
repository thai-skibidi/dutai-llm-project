# FINAL PRETRAINING CONFIGURATION — DENSE 129M (read-only audit, 2026-11-23; bs6 MEASURED + config APPLIED 2026-11-23)

Labels: **FACT** · **MEASURED** · **ESTIMATE** · **NOT VERIFIED**.
Config **APPLIED** (approved 2026-11-23). Nothing runs until the user launches.

## Single recommended configuration (one official run)

| Parameter | Value | Basis |
|---|---|---|
| Model | Dense 129M, 128,994,048 params, bf16, grad-ckpt ON | FACT (verified count — real `MiniLLM` init) |
| Local batch / GPU | **6** (user target) | pre-check **PASSED** (BATCH6_FEASIBILITY.md, MEASURED) |
| Sequence length | 1024 | MEASURED safe (all runs); 2048 NOT VERIFIED — do not switch |
| World size | 2 (torchrun, HIP_VISIBLE_DEVICES=0,1) | MEASURED (DDP verified) |
| Gradient accumulation | 1 | — |
| Global batch | 12 | 6 × 2 × 1 |
| Tokens per optimizer step | 12,288 | exact |
| **Total token budget** | **2.58 B** (2,579,880,960 = 128,994,048 × 20) | Chinchilla reference (see §Budget rationale); delivered as 2,579,890,176 tokens (9,216 over) |
| **Total optimizer steps** | **209,952** (ceil(2,579,880,960 / 12,288)) | exact |
| Warmup | **10,498 steps** (5% of 209,952 = 10,497.6, rounded up — preserves the original 500/10,000 = 5% ratio; NOT the mechanical 500) | ESTIMATE (ratio-preserving) |
| Learning rate | 1e-4 → min 1e-5 | FACT (config); strategy: keep 1e-4 at larger effective batch ("tunable, not a universal truth") |
| Scheduler | linear warmup → single-stage cosine to min_lr, clamped progress | FACT (src/config.py `lr_at`); resume does not reset LR (pure function of step) |
| Weight decay / betas | 0.1 / 0.9 / 0.95 | FACT (config) |
| Gradient clipping | 1.0 | FACT (config) |
| Validation cadence | **every 2,000 steps** (104 validations × 121.8 s MEASURED ≈ 3.52 h overhead ≈ 7.5% of the 46.9 h total) | ESTIMATE (derived from MEASURED 121.8 s/val) |
| Checkpoint cadence | **every 5,000 steps** (41 periodic + 1 final = 42 saves × 1.55 GB MEASURED; retention keeps 3 + final + best → steady ≈ 7.8 GB; save time ~15–30 s each — ESTIMATE, no isolated measurement) | ESTIMATE (derived) |
| Early stopping | ON: gate `tokens_seen ≥ 1 B` (reached at step 81,381), val improvement ≥ 0.01, patience 5 validations (no-improvement window = 5 × 2,000 steps = 122.88 M tokens) | FACT (mechanism, src/train.py:732–744); acts as a safety net in the second half of the run |
| Dataset | **TinyStories only** (387.63 M tokens/epoch → 6.66 epochs over 2.58 B, with replacement) | FACT (only dataset on disk); mixing NOT executable this round (no WT103 artifact, no download allowed) |
| Seed | 42 | FACT (existing) |
| Resume policy | resume from latest `step`/`final` checkpoint, same world size (2), same config; documented NOT bit-exact | FACT (mechanism) + MEASURED (run 180443) |
| Final evaluation | WikiText-2 (`data/eval/wikitext2/`) — held out, never used during training | FACT (not referenced by any config) |
| Launch | `HIP_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 src/train.py --config config/dense_129m.yaml` | FACT (script pattern, verified in src/train.py main()) |

## Config edits (APPLIED 2026-11-23, approved)

`config/dense_129m.yaml` train section: `batch_size: 6`, `total_steps: 209952`, `warmup_steps: 10498`, `val_interval: 2000`, `ckpt_interval: 5000`. (All other fields unchanged; early-stopping/retention fields already at approved values via dataclass defaults: `early_stopping=True`, `es_min_delta=0.01`, `es_patience=5`, `es_min_tokens=1,000,000,000`, `ckpt_keep=3`.)
- SHA256 after edit: `27207637d547945b1b95061d524fde341629799aa3d008c6426fcd66fe6ecbda` (before: `1d2ef159…` = the pilot's recorded `config_sha256`).
- Verified by real code: project loader reads all values; real `MiniLLM` init = **128,994,048 params**; cosine peak 1e-4 at step 10,498 / final 1e-5 at step 209,951.

## Scheduler check for the new step count

`lr_at(step, cfg)` (src/config.py:112–119): warmup `lr·(step+1)/warmup_steps` for step < 10,498 (LR reaches 1e-4 at step 10,498), then cosine to 1e-5 at step 209,952 with clamped progress. **Verified by source + runtime:** no reset on resume (pure function of step); the warmup 500 was NOT carried over mechanically — rescaled to 5% of the new total (10,498). At 0.741 s/step (MEASURED), warmup ≈ **2.2 h** of the 43.2 h raw compute (5%, as designed).

**Runtime (MEASURED bs6 basis):** raw compute 2.58 B = 209,952 × 0.741 s = **43.2 h** — an **ESTIMATE extrapolated from the 18-step pilot step time to the full run, NOT a measured full-run duration** (the pilot's 0.741 s/step IS measured). (For reference, the older measured bs4 basis 14,640 tok/s gives 48.95 h.) Validation overhead 3.52 h (104 × 121.8 s MEASURED). Checkpoint overhead ≈ 0.23 h (42 saves × ~20 s — ESTIMATE, no isolated measurement). **Expected total wall-clock: ≈ 46.9 h (≈ 1.96 days, measured bs6 basis).**

## Budget rationale (1 B vs 2.58 B) — single recommendation: **2.58 B**

- **20 tokens/parameter** is the Chinchilla (Hoffmann et al. 2022) compute-optimal ratio: for a model of N parameters, ≈ 20 N tokens is where "bigger model" and "more data" are balanced. 128,994,048 × 20 = **2,579,880,960 ≈ 2.58 B**.
- **1 B = 7.75 tokens/param — 61% below the reference.** No budget "guarantees" a good model; the reference is a compute-efficiency guideline, not a guarantee.
- Time (raw compute): 2.58 B ≈ **43.2 h at MEASURED bs6 step time (0.741 s/step)** (ESTIMATE extrapolated from the pilot; the older measured bs4 basis gives 48.95 h) — fits inside the strategy's 3-day Dense window with ~1 day margin (incl. 3.5 h validation + ~0.23 h checkpoint overhead: total ≈ 46.9 h). 1 B ≈ 16.7 h. The extra 1.58 B tokens (≈ 26.5 h at measured bs6 throughput) buy more learning signal than the wall-clock saved.
- **Repetition effect:** 2.58 B = **6.66 passes** over the 387.63 M-token unique corpus (with replacement). This is 6.66× exposure to 387.63 M unique tokens — **not 2.58 B unique tokens** (unique exposure per parameter = 387.63 M / 129 M ≈ 3.0 tok/param). Repetition raises overfitting risk — mitigated by the 1 B early-stopping gate (patience 5 × 2,000-step validations = 122.88 M-token window) and by monitoring val loss every 2,000 steps.
- **WT103 effect:** would add diversity, but is NOT on disk and cannot be downloaded this round — including it in this run is impossible; it is the recommended follow-up (70/30 mix).
- Fallback (only if total project time becomes critical): cut **MoE-8 first** (per the project rule), never shorten the Dense run silently.

## Pre-launch gate (in order)

1. Free both GPUs at launch time — `rocm-smi --showmeminfo vram --showuse` shows ≥ 12 GB free each (the bs6 pilot ran on free GPUs 2026-11-23; re-confirm at launch).
2. ~~Run the 18-step bs6 probe~~ — **PASSED** (run `gpu-pilot-20261123-192410`: 18/18 steps, peak 12.08 GiB < 13.9 GiB, finite).
3. ~~Apply the approved config edits~~ — **APPLIED** (SHA256 `27207637…`, verified by the project loader + real model init).
4. **Launch the single official run** (command above) — PENDING user launch.
