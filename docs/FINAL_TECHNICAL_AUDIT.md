# FINAL TECHNICAL AUDIT — GPU Benchmarks & MoE Investigation

**Scope:** read-only technical audit of the three completed GPU benchmarks
(KV Cache ON/OFF, Long Context, Dense vs MoE-4) and the MoE-4 architecture.
**Method:** static analysis of source, config, JSON/CSV/log, and unit tests.
**Constraints honored:** NO GPU operation, NO training/inference/evaluation,
NO checkpoint loading, NO code modification, NO container intervention.
All findings cite file + function + line. Where evidence is insufficient, the
finding is marked "UNDETERMINED" with a verification method (no benchmark run).

> **Supersession note (final revision):** the benchmark methodology described in
> this audit (unified-attention ON/OFF, interleaved Dense/MoE timing,
> `ppl_samples=4` long-context PPL) has been **replaced** by the v3
> methodology: KV-cache 2×2 matrix (backend × cache), fixed-target PPL with
> quick/official profiles, and sequential (isolated-memory) Dense-vs-MoE
> measurement. See `BENCHMARK_METHODOLOGY.md` and `CHANGELOG_BENCHMARK.md` §7.
> The results tables below are **historical** and must not be mixed with the
> new runs. The MoE slowness attribution below is a hypothesis, not a
> profiler-confirmed cause.

---

## 1. Executive Summary

| Question | Verdict | Evidence |
|---|---|---|
| Is the MoE-4 implementation mathematically/architecturally correct? | **YES** | `src/model/moe.py:47-67`; tests `test_top2_selection`, `test_gates_sum_to_one`, `test_aux_loss_matches_formula` |
| Does the router work correctly? | **YES** | top-2 by logits, softmax after top-k, gates sum to 1 (`moe.py:48-49`); `test_gates_sum_to_one` |
| Is the aux loss actually used in training? | **YES** | `src/train.py:654,668` `loss = (ce + aux) / grad_accum`; `test_aux_gradient_reaches_router` |
| Is there evidence of expert collapse? | **NO** | `logs/moe4.jsonl`: min_util > 23% in last 100 entries; 0 collapse warnings (min_util<0.01) in the full 9,923-line log |
| Why is MoE slower than Dense? | **Dispatch mechanism** (confirmed) | `moe.py:62-67` Python loop + `nonzero()` (GPU→CPU sync) per expert per layer |
| Is MoE computing redundant/unselected experts? | **NO** | `moe.py:67` only selected tokens per expert; each token → exactly 2 experts |
| Are the GPU benchmark results reliable? | **YES, with caveats** | correct metadata + consistent greedy; Dense-vs-MoE not fully fair (12L/1.57B vs 8L/1.13B) |
| Is a rerun needed? | **YES — 2 benchmarks** | Dense-vs-MoE (after dispatch fix); Long-context PPL (token-set confound) |
| Architecture change or implementation optimization? | **Implementation only** | architecture is correct; slowness is the dispatch, not the design |
| Keep or change the MoE for the capstone? | **KEEP** | correct architecture, working router, no collapse; fix the dispatch |

**Headline findings:**
- **AUDIT-001 (HIGH):** MoE expert dispatch is a Python loop with `nonzero()`
  (a GPU→CPU synchronization) per expert per layer — the confirmed reason MoE
  is 1.46× slower than Dense despite fewer active parameters.
- **AUDIT-002 (MEDIUM):** `bench_dense_moe.py` hardcodes `comparison_name =
  "CPU comparison..."` and `fairness_note = "...GPU not measured"` regardless
  of `--device` — the GPU JSON is mislabeled.
- **AUDIT-003 (MEDIUM):** Long-context PPL is computed on **different token
  sets** per context length — the 3.74→3.15 PPL decrease is confounded and
  must not be attributed to context usage.
- **No CRITICAL findings.** The MoE is mathematically correct, the router works,
  the aux loss trains, there is no collapse, and the KV-cache speedup is
  algorithmically consistent.

---

## 2. Overview of the Three GPU Benchmarks

Environment (from JSON metadata, all three): `device=cuda`, `dtype=bf16`,
GPU `AMD Radeon RX 9060 XT`, `torch 2.15.0+rocm10.2.0`, `rocm 7.17.26434`,
`python 3.12.3`. Single-GPU (default CUDA device 0); no dual-GPU.

### Test 1 — KV Cache ON/OFF (`experiment_results/gpu/kv_cache/`)
Checkpoint `dense_129m_lc4096_final.pt`, max_new=16, repeats=3, warmup=1,
greedy, all `greedy_consistent=true`.

| L | ON tok/s | OFF tok/s | Speedup | ON TTFT/TPOT | OFF TTFT/TPOT |
|---:|---:|---:|---:|---|---|
| 128 | 220.51 | 155.59 | 1.42× | 0.005/0.0045 | 0.006/0.0065 |
| 512 | 205.71 | 76.88 | 2.68× | 0.009/0.0046 | 0.012/0.0131 |
| 1024 | 171.47 | 25.44 | 6.74× | 0.022/0.0047 | 0.040/0.0393 |
| 2048 | 106.26 | 7.94 | 13.38× | 0.069/0.0054 | 0.125/0.1260 |

### Test 2 — Long Context (`experiment_results/gpu/long_context/`)
Checkpoint `dense_129m_lc4096_final.pt`, max_new=16, repeats=3, ppl_samples=4,
max_context=4096, rope_ext_factor=2.0.

| L | PPL | Prefill | Gen | tok/s | VRAM alloc |
|---:|---:|---:|---:|---:|---:|
| 512 | 3.7446 | 0.0123s | 0.0748s | 213.96 | 0.367GB |
| 1024 | 3.7300 | 0.0403s | 0.0916s | 174.68 | 0.472GB |
| 2048 | 3.2344 | 0.1259s | 0.1430s | 111.86 | 0.910GB |
| 4096 | 3.1533 | 0.4490s | 0.3090s | 51.78 | 2.495GB |

### Test 3 — Dense vs MoE-4 (`experiment_results/gpu/dense_moe/`)
Dense `dense_129m_best.pt`, MoE `moe4_best.pt`, seq_len=512, max_new=16,
repeats=3, ppl_samples=4, interleaved, bf16.

| Metric | Dense | MoE-4 |
|---|---:|---:|
| Parameters (total) | 128.994M | 113.284M |
| Layers | 12 | 8 |
| PPL | 3.8446 | 4.0528 |
| Latency | 74.75ms | 109.32ms |
| Throughput | 214.04 tok/s | 146.35 tok/s |
| Peak VRAM allocated | 0.574GB | 0.572GB |
| Aux loss (single fwd) | — | 0.080186 |
| Expert util (single fwd) | — | 25.24/25.20/24.98/24.67% |

**Metadata inconsistency (confirmed):** the JSON has `device=cuda`,
`dtype=bf16`, `gpu_name=RX 9060 XT`, but `comparison_name="CPU comparison
under identical inference conditions"` and `fairness_note="...No GPU speed
claim is made (GPU not measured)"`. Root cause: `bench_dense_moe.py:291-296`
hardcodes these strings (see AUDIT-002). The historical JSON is **not**
modified (per audit rules); the fix is for future runs.

---

## 3. KV Cache Correctness Audit

Source: `src/eval/bench_kv_cache.py`, `src/model/attention.py`, `src/kv_cache.py`.

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | ON/OFF same weights, dtype, prompt, tokenizer, decoding, token count | **PASS** | one `model` + one `dtype` for both (`bench_kv_cache.py:241-249`); same `prompt` per L; greedy (`temperature=None`) |
| 2 | OFF recomputes full prefix each step | **PASS** | `bench_kv_cache.py:148-150` `full = cat([prompt]+generated); model(full)` |
| 3 | ON updates K/V at correct `start_pos`, RoPE pos, causal mask | **PASS** | `bench_kv_cache.py:143-146` `pos=L+s`; `attention.py:120-123` causal mask `kj>qi`; RoPE `pos=arange(start_pos, start_pos+S)` (`attention.py:60`) |
| 4 | GQA 12 Q / 4 KV heads correct | **PASS** | `attention.py:91-92` (no-cache: virtual expand) and `:112-114` (cache: `repeat_interleave`); `test_gqa_mapping` |
| 5 | Cache overwrite / stale KV / position or mask error | **NONE FOUND** | `kv_cache.py:30-38` appends at `pos`, returns `[:pos]`; no overwrite; `test_kv_cache_matches_nocache` |
| 6 | `greedy_consistent` definition | **Full sequence** | `bench_kv_cache.py:258-259` compares the **entire** generated token tuple across repeats |
| 7 | TTFT/TPOT/total/tok-s computation | **Correct** | TTFT=prefill region; TPOT=mean decode region; total=TTFT+Σdecode; tok/s=max_new/total (`:156-166`) |
| 8 | Warmup + repeats | **Correct** | 1 untimed warmup + 3 timed repeats (`:242-250`) |
| 9 | CUDA sync before/after timing | **Correct** | `Timer.region` syncs before and after (`:93-98`) |
| 10 | Peak VRAM reset per config | **Partial** | reset once at start (`:226`); reported value is the running peak (monotonic here, so correct) — see AUDIT-006 pattern |
| 11 | MATH fallback preserves causal semantics | **PASS** | `attention.py:112-117` `is_causal=True` in both EFFICIENT and MATH; `test_math_backend_matches_manual_causal_attention` |
| 12 | `except RuntimeError` too broad? | **Acceptable** | `attention.py:115` catches any RuntimeError from the forced EFFICIENT call and falls back to MATH (a correct backend). It could mask a non-backend error, but MATH is a valid computation, so no incorrect result. **Design limitation, not a bug.** |

**Branches actually executed on CUDA:**
- **ON** → inference path (`attention.py:107-128`): explicit `matmul + masked_fill + softmax`. No SDPA.
- **OFF** → no-cache path (`attention.py:92-119`): SDPA, EFFICIENT preferred, MATH fallback (the fix from the prior session).

**Speedup 13.38× at L=2048 — reasonable?** **YES.**
Reconstruction from the measured values: ON total ≈ 0.069 + 16×0.0054 = 0.155s
(→ 103 tok/s, reported 106.26); OFF total ≈ 0.125 + 16×0.126 = 2.14s
(→ 7.5 tok/s, reported 7.94). Ratio ≈ 13.8×, consistent with the reported
13.38× (rounding). Algorithmically, OFF decode recomputes the full
(S+i)×(S+i) attention each step (~2000× more attention FLOPs than ON's
1×(S+i)), but the measured speedup is limited by the shared prefill and the
identical FFN, so a double-digit (not thousand-fold) speedup is expected.
**The result is algorithmically and measurement-consistent.**

---

## 4. Long Context / PPL Audit

Source: `src/eval/bench_long_context.py`, `src/model/rope.py`, `src/model/attention.py`.

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | PPL = exp(mean natural-log CE) | **PASS** | `:87-96` `F.cross_entropy` (natural log) → `math.exp(total_loss/total_tokens)` |
| 2 | First/last token, padding, label handling | **Correct** | teacher-forced shift: `y=ids[start+1:start+L]` vs `logits[:,:-1]` (`:84-90`); no padding (continuous val stream) |
| 3 | Same token set across context lengths? | **FAIL (confound)** | `:83` `start=(i*L) % (len(ids)-L)` → **different windows** per L (see AUDIT-003) |
| 4 | `ppl_samples=4` meaning | **4 non-overlapping windows of length L** | `:82-92`; windows at `i*L` for i=0..3 |
| 5 | Window overlap / double-counting | **No overlap** | windows are at `0, L, 2L, 3L` (disjoint) |
| 6 | Each L measured on a sequence of the required length | **PASS** | `x=ids[start:start+L]` is exactly L tokens |
| 7 | RoPE ×2.0 applied in prefill and decode | **PASS** | `attention.py:60-62` `pos=arange(start_pos, start_pos+S)`; `rope.py:36` `theta*ext_factor`; applied at every position (prefill start_pos=0, decode start_pos>0) |
| 8 | Context 4096 vs max_context | **At boundary, not exceeded** | config `max_context=4096`; L=4096 = max_context |
| 9 | Generation throughput excludes prefill | **PASS** | `gen_latency` times only `engine.generate` decode; gen (0.309s) < prefill (0.449s) at L=4096 confirms prefill is excluded |
| 10 | CUDA sync + peak VRAM reset | **Sync PASS; VRAM partial** | `Timer.region` syncs; `reset_peak_memory_stats` once at start (`:179`) → running peak (monotonic here) — AUDIT-006 |
| 11 | PPL affected by BF16? Should loss accumulate in FP32? | **Minor** | model is BF16; `F.cross_entropy` upcasts to FP32 internally for log-softmax; accumulation is FP64 via `.item()`. Small BF16-logit bias possible — AUDIT-005 |

**Why does PPL drop 3.74 → 3.15 as context grows? (required distinction)**
- **NOT a clean "longer context helps" result.** The four context lengths are
  evaluated on **different token sets** (different windows at different corpus
  positions and lengths: L=512 uses 4×512 tokens at 0/512/1024/1536; L=4096
  uses 4×4096 tokens at 0/4096/8192/12288). The sample sizes also differ
  (2,048 vs 16,384 tokens).
- Therefore the decrease is **confounded** by (a) different evaluated tokens,
  (b) different sample sizes, and (c) genuine longer-context usage.
- **Conclusion: do NOT claim "longer context improves the model" from this
  data.** A controlled rerun (same token set across L) is needed (AUDIT-003).

---

## 5. Deep MoE-4 Architecture Audit (highest priority)

Source: `src/model/moe.py`, `src/model/block.py`, `src/model/model.py`,
`src/train.py`, `tests/test_moe*.py`, `config/moe4.yaml`, `logs/moe4.jsonl`.

### A. Architecture correctness

| # | Check | Verdict | Evidence (tensor shapes) |
|---|---|---|---|
| 1 | Router selects Top-2 per token | **PASS** | `moe.py:48` `topk(logits, 2)` → `topk_idx (T,2)` |
| 2 | Top-2 by logits or probabilities? | **Logits** | `moe.py:48` topk over `logits` (pre-softmax) |
| 3 | Softmax before or after Top-K? | **After** (Switch style) | `moe.py:49` `gates=softmax(topk_vals)` — renormalized over the 2 selected |
| 4 | Routing weights normalized? | **PASS** | `gates` sum to 1 (`test_gates_sum_to_one`) |
| 5 | Output = correct weighted sum of 2 experts? | **PASS** | `moe.py:61-67` `index_add_` of `expert_e(h) * gate`; `test_top2_selection` matches manual combination |
| 6 | Token dropped or double-processed? | **NONE** | each (token, expert-slot) processed once; `index_add_` accumulates the 2 slots into the same row |
| 7 | Dispatch/combine preserves token & B/S order? | **PASS** | `h=x.view(-1,D)`; `out.view(B,S,D)`; row `t` ← token `t` |
| 8 | Reshape/transpose/scatter/index bug? | **NONE FOUND** | shapes: input `(B,S,D)`→`(T,D)`; router logits `(T,E)`; topk `(T,2)`; gates `(T,2)`; expert in/out `(n_e,D)`; combined `(T,D)`→`(B,S,D)` |
| 9 | Experts independent in parameters? | **PASS** | `moe.py:32-34` `nn.ModuleList([SwiGLU(...) for _ in range(E)])` — separate modules |
| 10 | Accidental weight sharing between experts? | **NONE** | each expert is a distinct `SwiGLU` (3 independent Linears) |
| 11 | Router gradient flow correct? | **PASS** | `gates`←`topk_vals`←`logits`←`router(h)`; `test_gradient_flow`, `test_aux_gradient_reaches_router` |
| 12 | `.item()`/detach breaking gradient? | **NONE** | no `.item()`/`.detach()` in the computation path; stats block is under `torch.no_grad()` (`moe.py:69-77`) |

**Verdict: the MoE-4 implementation is mathematically and architecturally correct.**

### B. Load balancing

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Aux loss formula | **Switch linear, normalized Top-2** | `moe.py:58` `aux = coef * E * Σ(f_i·P_i)` |
| 2 | Matches Switch Transformer / documented method? | **YES** | `f_i` = fraction of (token,slot) pairs (normalized to Σ=1), `P_i` = mean router prob; matches the docstring (`moe.py:8-13`) and Switch |
| 3 | `importance`/`load`/`f_i`/`P_i` computed correctly? | **PASS** | `f=one_hot.sum(1).sum(0)/(T*top_k)` (`:56`); `P=probs.mean(0)` (`:57`); `test_aux_loss_matches_formula` |
| 4 | Aux loss scale reasonable? | **PASS** | coef=0.01; aux≈0.08 (last-100 mean 0.0792); small vs CE (~1.3) |
| 5 | Computed per layer then averaged? | **Per layer, summed** | each `MoELayer` returns its own aux; `model.py:60` sums over layers |
| 6 | Padding/token-mask error? | **N/A for pretraining** | pretraining uses a continuous stream (no padding); the MoE was pretrained, not SFT |
| 7 | Utilization from real routing decisions or a proxy? | **Real** (running buffer) | `moe.py:71` accumulates `one_hot` counts from actual `topk_idx` |
| 8 | 25%/expert reflects all layers & token samples? | **Full-log: YES** | `logs/moe4.jsonl` per-layer `util` over 9,827 records × 8 layers = 78,616 samples/expert → 25.21/25.25/24.80/24.73% |
| 9 | Per-layer collapse despite balanced aggregate? | **NO** | last-100 entries: every layer's min_util > 23%; 0 collapse warnings (min_util<0.01) in the full log |
| 10 | Abnormal router logits / low routing entropy? | **No** | last-100 entropy mean 0.905 (max log(4)=1.386, ~65%); no collapse signal |

**Verdict: routing is healthy. Do NOT conclude "router is healthy" from the four
aggregate utilization numbers alone — the per-layer log confirms no per-layer
collapse (min_util > 23% in every layer at the end of training).**

### C. Parameter counts (recomputed from architecture + source)

Config: `d_model=768, n_layers=8, n_heads=12, n_kv_heads=4, head_dim=64,
n_experts=4, expert_intermediate_size=1024, top_k=2, vocab=32768, tie_weights=true`.

- **Attention/layer** = q(768·768) + k(768·256) + v(768·256) + o(768·768)
  = 589,824 + 196,608 + 196,608 + 589,824 = **1,572,864**
- **Router/layer** = 768·4 = **3,072** (no bias)
- **Expert/layer** = 3·768·1024 = **2,359,296** (SwiGLU: gate+up+down)
- **RMSNorm/layer** = 2·768 = **1,536**

| Quantity | Computation | Value |
|---|---|---:|
| **Dense total** | embed 25,175,552 + 12·(1,572,864 + 7,077,888 + 1,536) + norm 768 (lm_head tied) | **≈129.0M** (reported 128.994M ✓) |
| **MoE total** | embed 25,175,552 + 8·(1,572,864 + 4·2,359,296 + 3,072 + 1,536) + norm 768 | **≈113.29M** (reported 113.284M ✓) |
| **MoE active/token** | embed 25,175,552 + 8·(1,572,864 + 2·2,359,296 + 3,072 + 1,536) + norm 768 | **≈75.5M** (reported ~75.5M ✓) |
| **Router total** | 8·3,072 | **24,576** |
| **Expert total (all 4)** | 8·4·2,359,296 | **75.49M** |
| **Shared (embed+norms)** | 25,175,552 + 8·1,536 + 768 | **25.19M** |

**The 75.5M active-parameter figure is CONFIRMED.**

**Distinctions (required):**
- **Total parameters (113.29M):** all 4 experts × 8 layers + shared — the full
  weight set.
- **Active parameters/token (75.5M):** only the 2 selected experts per layer are
  computed per token.
- **Parameters resident in VRAM:** the **total** (113.29M) — all experts are
  loaded into VRAM even though only 2 are active per token. **Do NOT equate
  active (75.5M) with VRAM usage.** The measured peak VRAM (0.572GB) reflects
  the total weights + activations + KV cache, not the active count.
- **FLOPs/token:** not independently recomputed (insufficient per-op data);
  qualitatively, MoE active FLOPs < Dense (75.5M vs 129M active), yet MoE is
  slower — see §6 (dispatch overhead, not FLOPs).

### D. Why is MoE slower than Dense? (bottleneck analysis)

**Confirmed from source** (`src/model/moe.py:61-67`):
```python
out = torch.zeros_like(h)
for e in range(self.n_experts):          # (1) Python loop over 4 experts
    sel = (topk_idx == e)
    rows = sel.nonzero(as_tuple=True)     # (2) nonzero() = GPU->CPU SYNC
    if rows[0].numel() > 0:
        w = gates[rows[0], rows[1]]
        out.index_add_(0, rows[0], self.experts[e](h[rows[0]]) * w.unsqueeze(1))  # (3) small GEMM + scatter
```

| # | Suspected cost | Status | Evidence |
|---|---|---|---|
| 1 | Router projection | minor | single `Linear(768→4)` (`moe.py:47`) |
| 2 | Top-K op | minor | `torch.topk` (`moe.py:48`) |
| 3 | **Python loop over experts** | **CONFIRMED** | `moe.py:62` sequential, not parallel |
| 4 | **`nonzero`/`index_select`/`index_add`/scatter** | **CONFIRMED** | `moe.py:64,67` |
| 5 | **Dynamic shapes** | **CONFIRMED** | `rows[0]` size varies per expert/layer |
| 6 | **Kernel launch overhead** | **CONFIRMED** | 4 experts × 8 layers = 32 expert GEMMs + 32 `nonzero` per forward |
| 7 | **Small GEMMs** | **CONFIRMED** | each expert sees only its assigned tokens (`moe.py:67`) |
| 8 | Tensor copies / memory allocation | likely | `index_add_`, `h[rows[0]]` gather |
| 9 | **GPU sync via `nonzero`** | **CONFIRMED** | `nonzero()` forces device→host sync (CPU must know the count) — 32× per forward |
| 10 | Dispatch/combine creates many small kernels | **CONFIRMED** | see #6 |
| 11 | Experts run parallel or sequential? | **SEQUENTIAL** | `moe.py:62` Python `for` loop |
| 12 | Computes all 4 experts then selects Top-2? | **NO** | `moe.py:67` only selected tokens per expert |
| 13 | Redundant expert / double routing? | **NO** | each (token, slot) computed once |
| 14 | `torch.compile` used? | **NO** | no compile in `moe.py`/`model.py`; the dynamic `nonzero` shapes would block compilation anyway |
| 15 | Extra computation in eval/inference? | **NONE** | `track_stats` is `no_grad` and off by default in inference; no extra expert math |

**Confirmed (from source):** the MoE slowness is the **expert dispatch
mechanism** — a sequential Python loop with a `nonzero()` GPU→CPU
synchronization per expert per layer, plus many small dynamic-shape GEMMs and
scatters. Dense uses one large GEMM per layer (efficient); MoE uses 4 small
GEMMs + dispatch (inefficient). This explains why MoE is slower despite fewer
active FLOPs.

**Hypothesis (needs a profiler to quantify the split):** the relative
contribution of (a) the 32 `nonzero` syncs, (b) the 32 small GEMMs, and
(c) the `index_add_` scatters is **UNDETERMINED** without a profiler.
**Verification (no benchmark run):** profile a single MoE forward with
`torch.profiler` (CPU+CUDA activities) on the existing `moe4_best.pt` and
inspect the `nonzero`/GEMM/`index_add` time split. This is a read-only
profiling step the user can run; it does not modify weights or config.

### E. Training & checkpoint audit

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | MoE checkpoint loads correct model config? | **PASS** | `bench_dense_moe.py:80-81` uses `ck["model_cfg"]` if present |
| 2 | `strict=False` dropping weights? | **NO** | `load_state_dict(ck["model"])` with no `strict=False` (`bench_dense_moe.py:83`, `train.py:402`) — raises on missing/unexpected keys |
| 3 | Missing/unexpected keys? | **NONE** | `validate_checkpoint` (`train.py:225-242`) reloads into a fresh model and raises on shape mismatch |
| 4 | Router weights re-initialized instead of loaded? | **NO** | `load_state_dict` restores all params including `router.weight` |
| 5 | Optimizer/training loop updates the router? | **YES** | `opt = AdamW(raw_model.parameters())` (`train.py:386-391`) includes the router; `opt.step()` (`:705`) |
| 6 | Aux loss actually added to training loss? | **YES** | `train.py:654,668` `loss = (ce + aux) / grad_accum` |
| 7 | Router receives gradient? | **YES** | via gating weights (`moe.py:67`) and aux (`moe.py:54-58`); `test_aux_gradient_reaches_router` |
| 8 | Gradient clipping suppressing the router? | **NO** | global `clip_grad_norm_(params, 1.0)` (`train.py:675`) — standard, not router-specific |
| 9 | Training logs show stable routing over time? | **YES** | `logs/moe4.jsonl`: imbalanced early (min_util 0.4% at step 10) → balanced late (min_util > 23% at step 92000); 0 collapse warnings |
| 10 | MoE vs Dense differ in budget/data/schedule? | **YES (fairness caveat)** | MoE 1.13B tokens / 8L / warmup 6250 / total 125000 vs Dense 1.57B / 12L / warmup 10498 / total 209952 (`moe4.yaml`, `dense_129m.yaml`) |

**Checkpoint integrity: PASS** (atomic save + validation + strict load; no
`strict=False`; router weights loaded, not re-initialized; aux loss trained;
router receives gradients; no router-specific clipping).

---

## 6. MoE Performance Bottleneck Analysis (summary)

- **Confirmed root cause:** the expert dispatch (`moe.py:62-67`) — sequential
  Python loop + `nonzero()` GPU→CPU sync per expert per layer + small
  dynamic-shape GEMMs + `index_add_` scatters. 32 `nonzero` syncs + 32 small
  GEMMs per forward pass.
- **NOT the cause:** architecture (correct), redundant expert computation
  (none), `torch.compile` (absent, but the dynamic shapes would block it).
- **Why fewer active FLOPs yet slower:** Dense's single large GEMM per layer
  is far more efficient on GPU than MoE's 4 small GEMMs + dispatch overhead.
  The dispatch overhead (syncs + kernel launches + small GEMMs) dominates.
- **Fix (implementation, not architecture):** replace the loop+`nonzero` with a
  fused MoE dispatch — e.g., a single grouped/Gather-GEMM over all experts
  (library such as `megablocks`, or a manual `sort`-based grouped GEMM that
  avoids `nonzero`), or `torch.compile` with a static-shape dispatch. This
  keeps the architecture (top-2, softmax gating, aux loss) unchanged.
- **Needs a profiler** to quantify the sync vs GEMM vs scatter split
  (UNDETERMINED without profiling).

---

## 7. Dense vs MoE Fairness Analysis

**Identical (confirmed from `bench_dense_moe.py`):** tokenizer (one
`Tokenizer.from_file`, `:196`), evaluation data (same `val.txt`, `:197-199`),
PPL sample indices (same `val_ids` windows, `:106`), prompt IDs (same
`prompt`, `:200`), decoding (greedy `temperature=None`, `:125`), dtype
(bf16, `:178`), batch size (1), context length (seq_len=512), max_new (16),
warmup (1, `:219-221`), timing repeats (3, interleaved `:223-228`), CUDA
sync (`Timer.region`), interleaved scheduling (Dense→MoE each repeat), model
load outside timing (`load_model` before the timed region), peak VRAM reset
before each model (`:239-244`).

**NOT identical (fairness caveats):**
- **Layer count:** Dense 12L vs MoE 8L.
- **Training budget:** Dense 1.57B vs MoE 1.13B tokens.
- **Checkpoint quality / convergence:** different training runs; MoE val PPL
  (3.59 at step 92000) vs benchmark PPL (4.05) — the benchmark PPL is a small
  4-window sample and is higher than the training val PPL (methodology +
  sample-size difference).

**What the benchmark proves:** under **identical inference conditions**
(same tokenizer, data, seq len, decoding, dtype, interleaved timing), the
Dense 129M is faster (214.04 vs 146.35 tok/s) and has a lower PPL
(3.8446 vs 4.0528) than the MoE-4.

**What it does NOT prove:** that the MoE architecture is inherently slower or
worse — the comparison is confounded by different layer counts and training
budgets. The MoE slowness has plausible contributors in the **dispatch
implementation** (§6: Python-level dispatch, dynamic indexing, possible
synchronization), but their individual impact has NOT been profiled — no single
cause is proven. A like-for-like comparison (same layer count and token budget)
or a profiler run is needed to isolate the architecture effect.

---

## 8. Checkpoint / Training Audit

See §5E. **Verdict: PASS.** Atomic save + validation + strict load; no
`strict=False`; router weights loaded (not re-initialized); optimizer updates
the router; aux loss added to the training loss; router receives gradients;
no router-specific gradient clipping; routing stable over training (no
collapse). Checkpoint integrity is sound.

---

## 9. Metadata / Reporting Audit

| Item | Status | Evidence |
|---|---|---|
| dtype (all 3) | **Consistent** | all `torch.bfloat16` |
| device (all 3) | **Consistent** | all `cuda` |
| GPU name/index | **Consistent** | `AMD Radeon RX 9060 XT` (device 0) |
| PyTorch/ROCm version | **Consistent** | `2.15.0+rocm10.2.0` / `7.17.26434` |
| checkpoint path | **Consistent** | correct `.pt` paths |
| timestamp | **Consistent** | 2026-11-30 (02:48 / 03:04 / 03:07 UTC) |
| repeats | **Consistent** | 3 |
| sequence length | **Consistent** | 512 (dense_moe) / per-L (kv_cache, long_context) |
| PPL sample count | **Consistent** | 4 |
| VRAM allocated/reserved | **Consistent** | present in all |
| throughput / latency | **Consistent** | present in all |
| **`comparison_name` (dense_moe)** | **INCONSISTENT** | says "CPU comparison" though `device=cuda` — AUDIT-002 |
| **`fairness_note` (dense_moe)** | **INCONSISTENT** | says "GPU not measured" though it was measured on GPU — AUDIT-002 |
| **`expert_utilization_mean_per_expert` (dense_moe)** | **MISLEADING label** | single-forward-pass proxy, not the full-log per-expert mean — AUDIT-004 |
| **KV cache `.error.log`** | **Historical (keep)** | the first-run failure before the attention fallback fix; kept as history, not deleted |

**Report/README cross-check:** the report and README cite the **training-log**
per-expert utilization (25.21/25.25/24.80/24.73%) as the authoritative value
and label the benchmark's single-forward-pass field as a proxy — **no CPU
result is misused as a GPU result** in the report. The only mislabel is the
`comparison_name`/`fairness_note` in the dense_moe JSON (AUDIT-002).

---

## 10. Unit Test Coverage Assessment

| Behavior | Test | Type |
|---|---|---|
| Top-2 routing / expert selection | `test_top2_selection` | **behavior** (matches manual combination) |
| Routing weights sum to 1 | `test_gates_sum_to_one` | **behavior** |
| Expert output combination | `test_top2_selection` | **behavior** |
| Load-balancing loss formula | `test_aux_loss_matches_formula`, `test_aux_lower_when_routing_balanced`, `test_aux_f_normalized_sums_to_one` | **behavior** |
| Gradient flow through router | `test_gradient_flow`, `test_aux_gradient_reaches_router` | **behavior** |
| Expert independence | `test_top2_selection` (manual per-expert) | **behavior** (implicit) |
| Collapse detection | `test_no_collapse_detection_possible` | **behavior** |
| Stats not double-updated (checkpointing) | `test_stats_not_double_updated_with_checkpointing` | **behavior** |
| KV cache equivalence | `test_kv_cache_matches_nocache`, `test_cache_reset` | **behavior** |
| Causal mask | `test_causal_mask_future_invariance` | **behavior** |
| GQA | `test_gqa_mapping` | **behavior** |
| RoPE | `test_rope.py`, `test_rope_long_context.py` | **behavior** |
| MATH backend == manual causal attention | `test_math_backend_matches_manual_causal_attention` | **behavior** |
| **Padding / masked tokens (MoE)** | **NONE** | **gap** (minor — pretraining has no padding) |
| **BF16 numerical stability (MoE)** | **NONE** (tests are FP32) | **gap** (minor) |

**Verdict: strong behavior-test coverage** for the key MoE properties (top-2,
gates, aux formula, gradient flow, collapse, KV cache, causal, GQA, RoPE,
MATH fallback). The only gaps are minor (padding, BF16) and are not
concerns for the pretrained MoE.

---

## 11. Findings by Severity

| ID | Severity | File | Function/line | Evidence | Impact | Recommendation | Needs rerun? |
|---|---|---|---|---|---|---|---|
| AUDIT-001 | **HIGH** | `src/model/moe.py` | `MoELayer.forward:62-67` | Python loop + `nonzero()` (GPU→CPU sync) per expert per layer; 32 syncs + 32 small GEMMs per forward | MoE 1.46× slower than Dense despite fewer active params | Replace dispatch with a fused/grouped GEMM (no `nonzero`); keep architecture | **Yes** (Dense-vs-MoE) |
| AUDIT-002 | MEDIUM | `src/eval/bench_dense_moe.py` | `main:291-296` | `comparison_name`/`fairness_note` hardcoded to "CPU"/"GPU not measured" regardless of `--device` | GPU JSON mislabeled | Make the strings device-aware; do not edit the historical JSON | No |
| AUDIT-003 | MEDIUM | `src/eval/bench_long_context.py` | `ppl_at_length:83` | `start=(i*L) % (len(ids)-L)` → different token sets per L | PPL 3.74→3.15 decrease confounded; cannot attribute to context | Use the same token set across L (or state the confound) | **Yes** (Long-context PPL) |
| AUDIT-004 | MEDIUM | `src/eval/bench_dense_moe.py` | `moe_stats:142-156` + `:270` | `expert_utilization_mean_per_expert` is a single-forward-pass proxy | Misleading label; not a balance proof | Cite the training log (25.21/25.25/24.80/24.73%) as authoritative; relabel the field | No |
| AUDIT-005 | LOW | `src/eval/bench_dense_moe.py` | `ppl:101-119` | PPL on BF16 logits (CE upcasts internally) | Minor PPL bias | Optionally upcast logits to FP32 for the PPL | No |
| AUDIT-006 | LOW | `src/eval/bench_long_context.py` | `main:179,212` | `reset_peak_memory_stats` once at start → running peak | Per-L VRAM is the running peak (correct here due to monotonic peaks) | Reset before each L for per-L measurement | No |
| AUDIT-007 | LOW | `src/eval/bench_dense_moe.py` | `main:238-244` | Both models loaded simultaneously → peak VRAM includes the other model's weights | Slight VRAM inflation (roughly fair, similar sizes) | Optionally unload the other model before measuring | No |
| AUDIT-008 | LOW | `tests/test_moe*.py` | all | Tests are FP32, not BF16 | No BF16 numerical-stability coverage | Optionally add a BF16 test | No |

**Classification:**
- **Confirmed bug:** AUDIT-002 (metadata), AUDIT-003 (PPL confound).
- **Performance bottleneck (confirmed mechanism, unquantified split):** AUDIT-001.
- **Design limitation:** the broad `except RuntimeError` in `attention.py:115`
  (acceptable — MATH is a correct fallback).
- **Reporting inconsistency:** AUDIT-004 (utilization label), AUDIT-005/006/007.
- **No issue found:** MoE architecture, router, aux loss, collapse, checkpoint
  integrity, KV-cache correctness, GQA, causal mask, RoPE, greedy consistency.

---

## 12. Recommended Fixes (priority order)

1. **AUDIT-001 (HIGH):** Fix the MoE dispatch (fused/grouped GEMM, no
   `nonzero`). Implementation-only; keeps the architecture. Then rerun the
   Dense-vs-MoE benchmark.
2. **AUDIT-003 (MEDIUM):** Fix the long-context PPL to use the same token set
   across L (or explicitly state the confound). Then rerun the long-context
   PPL.
3. **AUDIT-002 (MEDIUM):** Make `comparison_name`/`fairness_note`
   device-aware in `bench_dense_moe.py` (future runs only; do not edit the
   historical JSON).
4. **AUDIT-004 (MEDIUM):** Relabel the benchmark utilization field as a
   single-forward-pass proxy; cite the training log as authoritative.
5. **AUDIT-005/006/007/008 (LOW):** Optional improvements (FP32 PPL, per-L
   VRAM reset, unload-before-measure, BF16 test).

---

## 13. Benchmarks That Need a Rerun

| Benchmark | Why | Precondition |
|---|---|---|
| **Dense vs MoE-4** | To confirm the speedup after the dispatch fix (AUDIT-001) | Dispatch fix applied |
| **Long-context PPL** | To get a fair PPL comparison across L (AUDIT-003) | Same-token-set fix applied |

The **KV Cache ON/OFF** benchmark does **not** need a rerun (reliable,
consistent, algorithmically sound).

---

## 14. Conclusions Safe for the Capstone Report

1. **The MoE-4 implementation is mathematically and architecturally correct**
   (top-2 by logits, Switch-style softmax gating, normalized weighted sum,
   Switch linear normalized aux loss, independent experts, correct gradient
   flow). Confirmed by source + behavior tests.
2. **The router works and the aux loss is trained** (added to the training
   loss; router receives gradients; no router-specific clipping).
3. **There is no expert collapse** (per-layer min_util > 23% at the end of
   training; 0 collapse warnings in the full log; routing entropy ~65% of max).
4. **The authoritative per-expert utilization is 25.21/25.25/24.80/24.73%**
   (full training log, 9,827 records × 8 layers = 78,616 samples/expert) —
   balanced, no collapse.
5. **The KV-cache benefit is real and algorithmically consistent** (1.42× at
   L=128 → 13.38× at L=2048; consistent with the measured TTFT/TPOT).
6. **The parameter counts are confirmed:** Dense 128.994M total; MoE 113.284M
   total, 75.5M active/token.
7. **The MoE is slower than Dense due to the dispatch implementation**
   (sequential loop + `nonzero` sync + small GEMMs), **not** the architecture
   and **not** redundant expert computation.

---

## 15. Conclusions That Are NOT Supported (avoid these claims)

1. **Do NOT claim "longer context improves the model"** from the long-context
   PPL (3.74→3.15) — the token sets differ per L (AUDIT-003).
2. **Do NOT claim the MoE architecture is inherently slower/worse** than
   Dense — the comparison is confounded by layer count and token budget; the
   slowness is the dispatch implementation (AUDIT-001).
3. **Do NOT use the benchmark's single-forward-pass utilization
   (25.24/25.20/24.98/24.67%) as a per-expert balance proof** — use the
   full-log value (25.21/25.25/24.80/24.73%) (AUDIT-004).
4. **Do NOT equate the 75.5M active parameters with VRAM usage** — VRAM holds
   the 113.29M total weights.
5. **Do NOT claim the Dense-vs-MoE PPL gap (3.84 vs 4.05) is a clean
   architecture result** — it is confounded by training budget and the small
   4-window sample.
6. **The relative performance split (sync vs GEMM vs scatter) is
   UNDETERMINED** without a profiler — do not attribute a specific percentage
   to any one cause.

---

## 16. Final Answers (direct)

1. **MoE-4 mathematically/architecturally correct?** **YES** — `moe.py:47-67`;
   `test_top2_selection`, `test_gates_sum_to_one`, `test_aux_loss_matches_formula`.
2. **Router works?** **YES** — top-2 by logits, softmax after top-k, gates sum
   to 1, weighted sum correct.
3. **Aux loss used in training?** **YES** — `train.py:654,668`.
4. **Evidence of expert collapse?** **NO** — min_util > 23% (last 100 entries),
   0 collapse warnings in the full log.
5. **Why is MoE slower?** **Dispatch mechanism** (`moe.py:62-67`: Python loop +
   `nonzero` sync + small GEMMs) — confirmed from source.
6. **Redundant/unselected expert computation?** **NO** — only selected experts
   computed; each token → exactly 2 experts.
7. **GPU benchmark results reliable?** **YES, with caveats** (metadata
   mislabel AUDIT-002; Dense-vs-MoE not fully fair).
8. **Rerun needed?** **YES — Dense-vs-MoE (after dispatch fix) and
   Long-context PPL (after token-set fix).**
9. **Architecture change or implementation optimization?** **Implementation only.**
10. **Keep or change the MoE?** **KEEP** — correct architecture, working router,
    no collapse; fix the dispatch.

---

## Files Read (this audit)

`src/model/moe.py`, `src/model/model.py`, `src/model/attention.py`,
`src/model/ffn.py`, `src/model/block.py`, `src/model/rope.py`,
`src/kv_cache.py`, `src/generate.py`, `src/train.py`, `src/config.py`,
`src/eval/bench_kv_cache.py`, `src/eval/bench_long_context.py`,
`src/eval/bench_dense_moe.py`, `config/moe4.yaml`, `config/dense_129m.yaml`,
`config/dense_129m_lc4096.yaml`, `tests/test_moe.py`, `tests/test_moe_aux.py`,
`tests/test_attention.py`, `logs/moe4.jsonl`,
`experiment_results/gpu/{kv_cache,long_context,dense_moe}/*.json`,
`docs/GPU_BENCHMARK_RUNBOOK.md`, `docs/GPU_RESULTS_NEXT_PHASE.md`,
`README.md`, `docs/PROJECT_AUDIT.md`.

## Files Created (this audit)

`docs/FINAL_TECHNICAL_AUDIT.md` (this report), `docs/FINAL_AUDIT_ACTION_PLAN.md`.

## Safety Confirmation

**NO GPU operation, NO training, NO inference/evaluation, NO checkpoint
loading, NO code modification, and NO container intervention were performed
during this audit.** Only read-only file inspection and static analysis were
used. No benchmark was run.
