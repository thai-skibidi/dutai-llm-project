# DDP Stability Test — Summary (regenerated)

- World: 2 | local batch 8 | global batch 16 | seq 1024 | bf16
- Measured: 2597 steps over 30.0 min (target 30)
- **Throughput: 23625 tok/s global = 11813 tok/s/GPU**
- Step time (wall-clock): mean 0.6935s | median 1.0000s | p95 1.0000s (CPU launch only: 0.0211s)
- Loss: 8.920 → 2.119 (all finite: True)
- VRAM peak: torch(rank0) 4.748 GB | host {'0': 7.21, '1': 7.21, '2': 0.05}
- RAM peak: 2.61 GB | GPU util mean: 59.7%
- Drift: step_time 0.0769 | throughput -0.0714
- Checkpoint saved: True | val loss @50%: 2.5229
- Resume: {'started_at_step': 1409, 'steps': 20, 'loss_first': 2.6184029579162598, 'loss_last': 2.5849814414978027, 'all_finite': True, 'ok': True}
- Errors: none
- monitoring_unavailable samples: 0 | bad JSONL lines skipped: 0
- Both dGPUs participated: True
