# CHECKPOINT AND RECOVERY PLAN

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY** — chưa sửa code, chưa chạy test resume.
Quy ước: **ĐO** = đã đo thực tế · **EST** = ước tính · **GIẢ ĐỊNH** = cần verify.

---

## 1. Hiện trạng (verify code `train.py`)

| Hạng mục | Hiện trạng | Vấn đề |
|---|---|---|
| Save | rank-0 only, `torch.save` trực tiếp (272–285), mỗi `ckpt_interval` (config: 1000 steps) | **Không atomic write, không retention/rotation, không validate** |
| Resume | chỉ restore **model + optimizer + step** (137–144) | **RNG state được save (281) nhưng KHÔNG restore**; không sampler state, không tokens_processed, không mixture state → **không bit-exact** |
| Signal handling | **không có** | Ctrl+C / `docker stop` → mất tiến trình (chỉ giữ checkpoint lần cuối) |
| DDP coordination | không có barrier quanh checkpoint | risk: rank 1 tiếp tục training trong khi rank 0 save |

## 2. Periodic checkpoint

- **Interval: tính per-config** `round(1800s / step_time)` (mục tiêu ~30 phút, không cố định 1,200 steps):

| Config | Step time (EST) | Interval (steps) |
|---|---|---|
| Dense 129M, batch 8 (global 16) | ≈1.12s | **≈1,613** |
| Dense 129M, batch 12 (global 24) | ≈1.67s | **≈1,078** |
| MoE-4, batch 8 (global 16) | ≈1.12s (EST — active ≈ dense) | **≈1,613** |
| MoE-8, batch 4 (global 8) | ≈2.24s (EST) | **≈2,225** |

- **Đo save duration thực** (log `save_duration_s`) — estimate: Dense ≈ 10–30s (1.7GB write); MoE-8 ≈ 30–90s (6.5GB write) — NVMe (568GB free).
- **Không gây GPU memory spike:** save trên CPU (tensors `.cpu()` trước `torch.save`), không allocate thêm trên GPU; barrier giữ cả 2 rank chờ (GPU idle, không OOM).
- **Không save quá thường** (> mỗi 10 phút — I/O + barrier overhead) **cũng không quá hiếm** (> mỗi 60 phút — loss window lớn khi crash).

## 3. Graceful shutdown (SIGINT/SIGTERM)

**Signal handler (thiết kế — chưa implement):**
1. Nhận SIGINT/SIGTERM → đặt flag `shutdown_requested` (không interrupt giữa step).
2. Loop **dừng bắt đầu step mới** sau step hiện tại (safe boundary = sau `opt.step()` + log flush).
3. **Save checkpoint** (full state — mục 4) + flush JSONL/TensorBoard.
4. `dist.barrier()` → `dist.destroy_process_group()` → exit 0.

**Ctrl+C trigger save — YES** (SIGINT). **KHÔNG claim graceful save cho SIGKILL / mất điện / host crash** — các trường hợp đó chỉ giữ được checkpoint periodic lần cuối.

## 4. Checkpoint contents (bắt buộc)

| Field | Nguồn | Ghi chú |
|---|---|---|
| `model` | `raw_model.state_dict()` | |
| `optimizer` | `opt.state_dict()` | AdamW moments |
| `scheduler` | LR deterministic from step (`lr_at`) — lưu `step` + config | không cần state object (deterministic) |
| `global_step` | `step` | |
| `tokens_processed` | `tokens_seen` | |
| `sampler_state` | `sampler.epoch` + **block position trong epoch** (index iterator) | cần thêm tracking trong loop |
| `mixture_state` | per-dataset tokens consumed + block list seed/epoch | module mixing mới |
| `epoch/position` | như sampler_state | |
| **RNG per-rank** | `random.getstate()`, `np.random.get_state()`, `torch.get_rng_state()`, `torch.cuda.get_rng_state_all()` — **riêng cho TỪNG RANK** | mục 5 |
| `scaler` | `scaler.state_dict()` (chỉ khi fp16; bf16: không dùng) | |
| `config` | `model_cfg` + `train_cfg` (asdict) | |
| `tokenizer_version` | version + SHA256 | |
| `dataset_manifest` | SHA256 của .bin files + token counts | |

## 5. RNG per-rank & DDP coordination

**RNG state riêng từng rank:**
1. Tại checkpoint: mỗi rank build dict state riêng (python + numpy + torch CPU + CUDA/HIP per-rank).
2. `dist.all_gather_object(states)` → **rank 0 nhận đủ state cả 2 rank**.
3. Rank 0 save dict keyed by rank: `{"rng": {0: {...}, 1: {...}}, ...}`.
4. Resume: mỗi rank **load state của chính rank mình** (`ck["rng"][rank]`) → restore python/numpy/torch/CUDA.

**Đồng bộ (DDP):**
```
dist.barrier()          # cả 2 rank cùng step N
rank 0: save (full state, gồm RNG cả 2 rank)
dist.barrier()          # cả 2 rank chờ save xong
cả 2 rank: tiếp tục step N+1
```
→ Không rank nào chạy trước/sau; resume từ checkpoint nhất quán.

## 6. Atomic write

1. Write **`ckpt_stepN.pt.tmp`** (tên tạm, cùng directory — same filesystem).
2. Flush + close file.
3. **Validate** (re-load `torch.load(..., map_location="cpu")` — check keys + shape).
4. **`os.replace(tmp, final)`** (atomic rename — POSIX).
5. **Chỉ sau khi rename thành công** → rotate old checkpoints (mục 7).

## 7. Retention (rank-0-only, race-safe)

| Loại | Keep | Policy |
|---|---|---|
| Periodic | **3 recent** | Xoá cũ **chỉ sau khi checkpoint mới validate + rename thành công** |
| Best (theo weighted val) | **1** | **KHÔNG BAO GIỜ xoá khi rotate periodic** (tên riêng `*_best.pt`) |
| Final | **1** | **KHÔNG BAO GIỜ xoá** (tên riêng `*_final.pt`) |

- Retention **rank-0 only** (chỉ rank 0 save → chỉ rank 0 rotate — không race).
- Storage (EST): Dense ≈ **1.7GB/ckpt** (model 516MB + optimizer 1.03GB + state) · MoE-4 ≈ 2.6GB · MoE-8 ≈ **6.5GB** → 5 kept ≤ **33GB** — **568GB free (ĐO) — OK**.

## 8. Resume — verify plan (CHƯA CHẠY — chờ implementation approval)

**Test plan (sau khi code fix được implement):**
1. Chạy training 500 steps (Dense 129M, DDP 2 GPU) → checkpoint @ step 500.
2. **Kill** process (SIGTERM → graceful save; + 1 lần SIGKILL để test fallback periodic).
3. Resume từ checkpoint.
4. **Verify:**
   - `global_step` = 500; `tokens_processed` khớp.
   - **LR** = `lr_at(500, tcfg)` (không reset).
   - **Data position** = đúng block tiếp theo (sampler state).
   - **RNG state** restored (test: so sánh 100 token đầu của stream sau resume vs run liên tục — phải giống hệt).
   - **Loss continuity:** 100 steps sau resume — loss curve khớp run liên tục (sai số < 1e-3, bf16).
5. Pass criteria: 5/5 verify → resume PASS.

## 9. Issues / UNRESOLVED

1. **Sampler block position tracking:** hiện tại `train.py` chỉ track `sampler.epoch` (180–181) — **position trong epoch không track** → cần thêm (module mixing mới sẽ track block index).
2. **Save duration: EST** — đo thực khi implementation.
3. **Resume test: chưa chạy** — plan ở mục 8.
4. **tokens_seen không save** trong checkpoint hiện tại (227, 274–284) — thêm vào contents.
