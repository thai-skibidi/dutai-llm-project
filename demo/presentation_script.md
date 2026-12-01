# Capstone Demo — Presentation Script (unified terminal demo)

A ~10-minute live sequence. All commands run from the project root
(`/home/liltide/dutai-llm-project`), inside the `dutai-llm` container.

**Before the presentation (once, private):** run command 1 and type one prompt
to confirm the live path works end-to-end.

---

## 1. Start (30 s)

```bash
python3 demo/run_demo.py
```

Say: "One entry point, four modes. Everything reuses the project's real model
(`MiniLLM`), inference engine (`InferenceEngine`), KV cache, and the
self-trained byte-level BPE tokenizer (32,768). No wrapper framework. All
metrics on screen are measured live; anything historical is labeled 'recorded'
with its source."

## 2. Mode 1 — Dense vs MoE-4 (3 min)

Select `1` (default). Both models load (the banner shows arch + param counts
and the fairness caveat). Type a prompt, e.g.:

```
Once upon a time, a little robot found a broken clock.
```

Point at: both outputs, per-model metrics (prompt tokens, generated tokens,
TTFT, total/decode time, throughput, peak working VRAM), and the comparison
table (faster model, throughput/time/VRAM differences). Say: "Same prompt and
settings, but different architectures (12 vs 8 layers, 128.99M vs 113.28M
total / 75.54M active per token) — a fair-condition comparison, not a fully
equal one."

## 3. Mode 2 — KV cache (2 min)

`exit` → select `2`. Type the same prompt. The demo runs cache ON and OFF
(after one untimed warmup) and prints: per-run metrics, the live speedup
(shown as a fair comparison only when both runs generated the same token
count), the computed pre-allocated cache size, and the explanation:
"Without cache, every decode step recomputes attention over the full history;
with cache, only the new token's K/V is computed per step."

## 4. Mode 3 — Long context / RoPE (2 min)

`exit` → select `3`. LC4096 loads (banner: RoPE base-frequency scaling
θ' = θ × 2 + long-context fine-tuning; trained context 4096 — explicitly NOT
8192). Try:
- a target length: `1024` (synthetic context, clearly labeled)
- `needle` — simple recall probe at head/middle/tail (explicitly NOT the
  project's NIAH benchmark)

Point at: context tokens, prefill vs decode time, throughput, VRAM.

## 5. Mode 4 — Quantization (2 min)

`exit` → select `4`. The banner shows the live size measurement (FP state dict
vs INT8 payload + ratio), the recorded 2026-11-28 evidence (PPL delta, output
error — labeled recorded), and the storage-vs-compute facts. Type a prompt:
both outputs appear (differences come from quantization error). Say: "This is
storage-only quantization: int8 file → dequantize → bf16/fp32 inference. There
is no INT8 GEMM kernel on gfx1200 (ROCm 10.2), so no INT8 compute speedup is
claimed. FP8 is not implemented."

## 6. Close (1 min)

- `exit` → `0`. Results for the session are in `demo/results/` (JSON per
  prompt + CSV per mode).
- Honest scope: 129M-parameter models, English-only training domain
  (TinyStories); INT8 storage-only on gfx1200; FP8 not implemented; the
  academic report does not follow the IEEE two-column template (stated on
  page 1).
- Point to `demo/README.md` for the exact commands, checkpoint placement, and
  troubleshooting.

---

## Fallback (if the live GPU is unavailable)

```bash
python3 demo/run_demo.py --device cpu --max-new 32
```

Expect a few tokens/second (fp32, 129M); VRAM metrics show "n/a (CPU)". The
KV-cache ON/OFF comparison still works on CPU; cite the recorded GPU numbers
(2026-11-30: 1.18×–8.78× end-to-end, 1.19×–18.10× per decode token) as the
benchmark evidence, labeled recorded.
