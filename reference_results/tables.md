
### Strict FP32 (median of runs; spread = max/min of run medians)

| Batch | Variant | Median ms | Run spread | vs eager | img/s | CUDA kernels | Peak MB | Rel. diff to eager |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | eager | 4.365 | 0.8% (3 runs) | 1.00x | 229 | 205 | 319 | 0.0e+00 |
| 1 | fold | 4.329 | 0.7% (3 runs) | 1.01x | 231 | 205 | 318 | 4.8e-07 |
| 1 | kernel | 4.161 | 0.7% (3 runs) | 1.05x | 240 | 140 | 318 | 4.8e-07 |
| 1 | compile | 5.134 | 1.5% (3 runs) | 0.85x | 195 | 205 | 322 | 9.4e-07 |
| 8 | eager | 20.858 | 2.0% (3 runs) | 1.00x | 384 | 228 | 392 | 0.0e+00 |
| 8 | fold | 20.025 | 2.1% (3 runs) | 1.04x | 400 | 228 | 374 | 8.1e-07 |
| 8 | kernel | 17.847 | 2.3% (3 runs) | 1.17x | 448 | 163 | 374 | 8.1e-07 |
| 8 | compile | 22.055 | 2.6% (3 runs) | 0.95x | 363 | 200 | 368 | 1.3e-06 |

### TF32 enabled (median of runs; spread = max/min of run medians)

| Batch | Variant | Median ms | Run spread | vs eager | img/s | CUDA kernels | Peak MB | Rel. diff to eager |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | eager | 2.796 | 0.8% (3 runs) | 1.00x | 358 | 199 | 319 | 0.0e+00 |
| 1 | fold | 2.718 | 1.6% (3 runs) | 1.03x | 368 | 199 | 319 | 8.9e-04 |
| 1 | kernel | 2.560 | 1.6% (3 runs) | 1.09x | 391 | 134 | 319 | 8.9e-04 |
| 1 | compile | 2.980 | 2.3% (3 runs) | 0.94x | 336 | 174 | 328 | 2.9e-04 |
| 8 | eager | 17.292 | 2.1% (3 runs) | 1.00x | 463 | 222 | 392 | 0.0e+00 |
| 8 | fold | 16.506 | 2.2% (3 runs) | 1.05x | 485 | 222 | 378 | 1.1e-03 |
| 8 | kernel | 13.991 | 2.1% (3 runs) | 1.24x | 572 | 157 | 378 | 1.1e-03 |
| 8 | compile | 13.691 | 1.7% (3 runs) | 1.26x | 584 | 159 | 368 | 5.4e-04 |

Environment: {'gpu': 'NVIDIA GeForce RTX 4050 Laptop GPU', 'driver': '595.112.07', 'torch': '2.8.0+cu128', 'torch_cuda': '12.8', 'cudnn': 91002, 'ac_power': True, 'power_profile': 'performance'}
Run timestamps: 2026-12-19 20:39:06 to 2026-12-19 20:47:00
