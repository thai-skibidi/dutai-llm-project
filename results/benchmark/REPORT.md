# Pilot Benchmark Report

Generated: 2026-11-22 13:29:37 +0000

## GPU Mapping
- torch: 2.15.0+rocm10.2.0 | hip: 7.17.26434 | devices: 3
- PyTorch[0] = ROCm GPU[0] = PCI 0000:03:00.0 | AMD Radeon RX 9060 XT [dGPU] | 16 CUs | VRAM 0.54GB free / 17.1GB total | matmul+backward: ok
- PyTorch[1] = ROCm GPU[1] = PCI 0000:07:00.0 | AMD Radeon RX 9060 XT [dGPU] | 16 CUs | VRAM 0.54GB free / 17.1GB total | matmul+backward: ok
- PyTorch[2] = ROCm GPU[2] = PCI 0000:1B:00.0 | AMD Radeon Graphics [iGPU] | 1 CUs | VRAM 7.87GB free / 7.88GB total | matmul+backward: ok
- **GPU check OK: True** | min free VRAM: 0.54 GB (sufficient for pilot: False)
- GPU-limiting env vars: none (all devices visible)

### Smoke — pilot_dense_smoke_bf16.jsonl (reconstructed from JSONL)
- steps: 1 | errors: 0
- errors: 0
- **ok: True**

### Warmup — pilot_dense_warmup_bf16.jsonl (reconstructed from JSONL)
- steps: 100 | errors: 0
- errors: 0
- **ok: True**

### Benchmark (FP32) — pilot_dense_benchmark_fp32.jsonl (reconstructed from JSONL)
- steps: 300 | errors: 0
- errors: 0
- **ok: None**

### Benchmark (BF16) — pilot_dense_benchmark_bf16.jsonl (reconstructed from JSONL)
- steps: 300 | errors: 0
- errors: 0
- **ok: None**

### Soak — pilot_dense_soak_bf16.jsonl (reconstructed from JSONL)
- steps: 4043 | errors: 0
- errors: 0
- **ok: True**

## Safety Summary
- OOM events: none
- NaN/Inf events: none
- monitoring_unavailable samples: 968

## Throughput Summary (measured)
| Run | tokens/s | step median (s) | p95 (s) | VRAM peak (GB) | RAM peak (GB) | util mean (%) |
|---|---|---|---|---|---|---|
| pilot_dense_benchmark_bf16.jsonl (jsonl, approx) | 12777.9 | 0.6411 | 0.6424 | 4.444 | 2.378 | None |
| pilot_dense_benchmark_fp32.jsonl (jsonl, approx) | 8763.0 | 0.9347 | 0.9362 | 5.48 | 1.733 | None |

## Execution Summary
- Mode: single-GPU (cuda:0) unless a DDP run is present
- DDP runs found: 0
- Note: for fair single-GPU vs DDP comparison, compare per-GPU tokens/s; DDP global batch = local batch × world size (do not double the batch silently)
