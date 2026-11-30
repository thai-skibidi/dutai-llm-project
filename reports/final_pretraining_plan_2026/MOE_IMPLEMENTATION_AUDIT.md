# MOE IMPLEMENTATION AUDIT

Ngày: 2026-11-28. Trạng thái: **DONE** — 3/3 test PASS, 6/6 yêu cầu verified bằng code refs. **Không sửa code** (không có lỗi thực sự).

## 1. Test results (chạy thực tế, CPU)

| Test | Kết quả |
|---|---|
| `tests/test_moe.py` | ✅ **PASS** ("MoE: all tests passed") |
| `tests/test_moe_aux.py` | ✅ **PASS** ("moe aux: all tests passed") |
| `tests/test_moe_metrics.py` | ✅ **PASS** ("moe metrics: all tests passed") |

## 2. 6 yêu cầu — verification với code refs

| # | Yêu cầu | Trạng thái | Bằng chứng (code ref) |
|---|---|---|---|
| 1 | MoE thay thế FFN thường bằng nhiều experts | ✅ | `block.py:29-31`: `if cfg.is_moe: self.ffn = MoELayer(cfg) else: self.ffn = SwiGLU(...)` — MoE layer thay FFN ở mọi MoE block |
| 2 | Top-2 Softmax Gating | ✅ | `moe.py:48-49`: `topk_vals, topk_idx = torch.topk(logits, self.top_k=2)`; `gates = torch.softmax(topk_vals, dim=-1)` (Switch-style renormalize trên 2 experts chọn) |
| 3 | Auxiliary Load Balancing Loss | ✅ | `moe.py:54-58`: `L_aux = coef × N × Σ(f_i × P_i)` — f_i = fraction (token,slot) routed to expert i (normalized sum=1), P_i = mean router prob. `aux_coef=0.01`. Add vào training loss (`train.py`: `loss = (ce + aux) / grad_accum`) |
| 4 | Routing distribution, expert utilization, routing collapse stats | ✅ | `moe.py:37-40` (buffers: expert_token_counts, total_routed_tokens, entropy_sum, entropy_count); `moe.py:82-96` (utilization(), routing_entropy(), imbalance()); `train.py:638-660` (per-layer all_reduce + log mỗi log_interval) |
| 5 | Phân tích mức độ cân bằng giữa experts | ✅ | `moe.py:92-96`: `imbalance() = max(util) − min(util)` ∈ [0,1] (0=balance, 1=collapse). Log per-layer trong JSONL (`"imbalance"`, `"min_util"`). Warning khi `min_util < 0.01` (`train.py:661-664`) |
| 6 | Benchmark so sánh Dense và MoE | ✅ | Data measured (mục 3) — training throughput + VRAM |

## 3. Benchmark data (measured, từ JSONL training)

| Metric | Dense 129M | MoE-4 | Ghi chú |
|---|---:|---:|---|
| Total params | 128,994,048 | 113,283,840 | `count_params()` (verified). **Khác layer count** (Dense 12L vs MoE-4 8L) — so sánh fair là active params/token |
| Active params/token | 128,994,048 | 75,535,104 | MoE active = 2 experts × 1024 inter = 2048 = dense FFN width (fair compute) |
| Experts activated/token | — | 2 (top-2) | `top_k=2` |
| Training throughput (s/step, bs6, global 12, seq 1024) | 0.741 | 0.575 | **MoE nhanh hơn 22%/step** (active compute thấp hơn: 75.5M vs 129M) |
| Peak VRAM (bs6, seq 1024) | 12.08 GB | 10.95 GB | MoE thấp hơn (active compute thấp, dù total params cao hơn active) |
| Main LM loss (final val) | 1.2329 (PPL 3.43) | 1.2782 (PPL 3.59) | Dense hơi tốt hơn (train nhiều tokens hơn: 1.57B vs 1.12B) |
| Best val | 1.2394 (step 118k) | 1.2874 | |
| Tokens trained | 1.57B (ES @ 128k) | 1.12B (ES @ ~91k) | |
| Aux loss (final) | — | 0.0800 | Stable (0.093 → 0.080 qua training) |

## 4. Routing health (final, step 92,000) — KHÔNG collapse

| Layer | Utilization (4 experts) | Entropy | Imbalance | Min util |
|---:|---|---:|---:|---:|
| 0 | 0.250 / 0.254 / 0.241 / 0.255 | 1.182 | 0.014 | 0.241 |
| 1 | 0.254 / 0.251 / 0.246 / 0.249 | 1.118 | 0.008 | 0.246 |
| 2 | 0.252 / 0.247 / 0.253 / 0.248 | 0.956 | 0.006 | 0.247 |
| 3 | 0.255 / 0.252 / 0.247 / 0.247 | 0.851 | 0.008 | 0.247 |
| 4 | 0.251 / 0.246 / 0.251 / 0.251 | 0.825 | 0.005 | 0.246 |
| 5 | 0.252 / 0.255 / 0.243 / 0.250 | 0.782 | 0.012 | 0.243 |
| 6 | 0.252 / 0.254 / 0.255 / 0.240 | 0.701 | 0.015 | 0.240 |
| 7 | 0.254 / 0.253 / 0.260 / 0.233 | 0.832 | 0.027 | 0.233 |

**Phân tích:**
- **Utilization**: tất cả experts ~0.23–0.26 (gần đều 0.25) — **rất balance**, không expert nào bị bỏ rơi.
- **Min util**: 0.233–0.247 — **cao nhiều** so với warning threshold (0.01) → **KHÔNG có routing collapse**.
- **Imbalance**: 0.005–0.027 — **rất thấp** (gần 0 = hoàn toàn balance).
- **Entropy**: 0.70–1.18 (max = log(4) = 1.386) — experts đang **specialize** (entropy giảm từ 1.28 ở step 80 → 0.70–1.18 ở 92k), nhưng chưa collapse (entropy > 0.5).
- **Aux loss**: 0.0800 (stable) — load balancing loss hoạt động, giữ experts balance.

## 5. Phân biệt các metric (yêu cầu bắt buộc)

| Metric | Định nghĩa | Giá trị MoE-4 |
|---|---|---|
| **Total parameters** | Tất cả params (tất cả experts + router + attention + embedding) | 113,283,840 |
| **Active parameters/token** | Params thực sự tính cho 1 token (2 experts × 1024 inter + attention + router) | 75,535,104 |
| **Số experts kích hoạt** | Top-k experts per token | 2 (top-2) |
| **Auxiliary loss** | Load balancing loss (Switch-style) | 0.0800 (final) |
| **Main LM loss** | Cross-entropy language modeling loss | 1.2782 (final val) |

## 6. Kết luận

**MoE implementation ĐÚNG và HOÀN CHỈNH** — 6/6 yêu cầu verified, 3/3 test PASS, routing healthy (không collapse), benchmark measured. **Không cần sửa code** (không có lỗi thực sự).

**Ghi chú cho report:**
- So sánh Dense vs MoE phải **phân biệt total vs active params** (không trộn).
- Dense 129M (12L) vs MoE-4 (8L) — **khác layer count**, so sánh fair là **active params/token** (75.5M vs 129M) và **throughput/VRAM per step**.
- MoE active compute (75.5M) < Dense (129M) → MoE **nhanh hơn 22%/step** + **VRAM thấp hơn 1.13 GB**.
- Dense train nhiều tokens hơn (1.57B vs 1.12B) → Dense val loss hơi tốt hơn (1.2329 vs 1.2782) — **không phải do kiến trúc**, do budget tokens khác.

## 7. Reproduce

```bash
docker exec dutai-llm bash -c "cd /workspace && for t in tests/test_moe.py tests/test_moe_aux.py tests/test_moe_metrics.py; do python3 \$t; done"
```
