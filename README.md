# thunder-fusion

Eager torchvision ResNet50 versus a BatchNorm-folded variant with a custom CUDA epilogue kernel, benchmarked for latency on one laptop GPU. The question: how much of ResNet50 inference time is BatchNorm and elementwise work that can be removed, and how much of that can be recovered by hand?

**Result:** at batch 8 in strict FP32 the fused model runs in 17.85 ms versus 20.86 ms for eager (**1.17x**), with about 65 fewer CUDA kernels. With TF32 enabled the gain is 1.24x. The convolutions are unchanged cuDNN calls, so this is not a fused convolution.

## What is fused

- **`fold`**: every Conv+BatchNorm pair is folded into one convolution with a bias (`torch.nn.utils.fusion.fuse_conv_bn_eval`, eval mode only). ReLU and the residual add stay as stock PyTorch ops.
- **`kernel`**: the same fold, with the bias removed from the convolution, followed by one custom CUDA kernel per convolution that does `relu(y + bias)` or, for the last convolution of each bottleneck, `relu(y + bias + residual)` in place (`thunder_fusion/kernels/fused_epilogue.cu`). 49 epilogue calls per forward (33 bias+ReLU, 16 bias+residual+ReLU); the 4 downsample convolutions keep a separate bias add.
- Not fused: the convolutions (cuDNN), max-pool, global average pool and the final linear layer.

## Results

RTX 4050 Laptop GPU (6 GB), driver 595.112.07, PyTorch 2.8.0+cu128, cuDNN version code 91002, nvcc 12.8.93, AC power, power profile `performance`. Eval mode, random weights (seed 0) with randomised BatchNorm statistics, so this measures latency, not accuracy. Each number is the median of 3 runs. Within a run, the latency is the median of 7 repeats of 100 back-to-back forwards timed with CUDA events after 30 warmup forwards, with `cudnn.benchmark` on. Each run is a separate process per batch size. Source: [`reference_results/tables.md`](reference_results/tables.md) and the `bench_*.json` files.

### Strict FP32 (TF32 off)

| Batch | Variant | Median ms | Run spread | vs eager | img/s | CUDA kernels | Rel. diff to eager |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | eager | 4.365 | 0.8% | 1.00x | 229 | 205 | 0 |
| 1 | fold | 4.329 | 0.7% | 1.01x | 231 | 205 | 4.8e-07 |
| 1 | kernel | 4.161 | 0.7% | 1.05x | 240 | 140 | 4.8e-07 |
| 1 | compile | 5.134 | 1.5% | 0.85x | 195 | 205 | 9.4e-07 |
| 8 | eager | 20.858 | 2.0% | 1.00x | 384 | 228 | 0 |
| 8 | fold | 20.025 | 2.1% | 1.04x | 400 | 228 | 8.1e-07 |
| 8 | kernel | 17.847 | 2.3% | 1.17x | 448 | 163 | 8.1e-07 |
| 8 | compile | 22.055 | 2.6% | 0.95x | 363 | 200 | 1.3e-06 |

### TF32 enabled

| Batch | Variant | Median ms | Run spread | vs eager | img/s | CUDA kernels | Rel. diff to eager |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | eager | 2.796 | 0.8% | 1.00x | 358 | 199 | 0 |
| 1 | fold | 2.718 | 1.6% | 1.03x | 368 | 199 | 8.9e-04 |
| 1 | kernel | 2.560 | 1.6% | 1.09x | 391 | 134 | 8.9e-04 |
| 1 | compile | 2.980 | 2.3% | 0.94x | 336 | 174 | 2.9e-04 |
| 8 | eager | 17.292 | 2.1% | 1.00x | 463 | 222 | 0 |
| 8 | fold | 16.506 | 2.2% | 1.05x | 485 | 222 | 1.1e-03 |
| 8 | kernel | 13.991 | 2.1% | 1.24x | 572 | 157 | 1.1e-03 |
| 8 | compile | 13.691 | 1.7% | 1.26x | 584 | 159 | 5.4e-04 |

- `compile` is `torch.compile(model, dynamic=False)` in a fresh process per batch size. With TF32 at batch 8 it is within run spread of the hand kernel; in strict FP32 it is slower than eager. An earlier run, in a different configuration (both batch sizes compiled in one process, before `dynamic=False`), measured 16.7 ms at batch 8 in FP32. I could not reproduce or explain that number, so treat the `compile` row as configuration-sensitive and not as a statement about `torch.compile` in general.
- Relative difference is `max|out - eager| / max|eager|`. The TF32 figures compare against TF32 eager, so they are not comparable with the FP32 ones. The benchmark refuses to time a variant that exceeds its tolerance (1e-3 FP32, 2e-2 TF32).
- Latency is averaged over back-to-back forwards, not a per-request time with a synchronise after each call.

## Where the time goes

A separate profiling session (`profile_ops.py`, 20 forwards per variant, batch 8, strict FP32; [`reference_results/ops_bs8.txt`](reference_results/ops_bs8.txt)). The absolute times differ a little from the table above because it is another session. GPU time per forward:

| | eager | fold | kernel |
|---|---:|---:|---:|
| convolution / GEMM | 13.83 ms | 13.78 ms | 14.33 ms |
| BatchNorm | 2.51 ms | none | none |
| elementwise (bias / add / ReLU) | 3.71 ms | 5.51 ms | 0.32 ms |
| custom epilogue | none | none | 3.11 ms |
| GPU-busy total | 20.36 ms | 19.60 ms | 18.03 ms |

- In eager, BatchNorm plus elementwise work is about 30% of GPU time and the convolutions about 68%. That is the ceiling for any fusion that leaves the convolutions alone.
- `fold` removes 53 BatchNorm kernels but adds 53 separate bias-add kernels, which is why it gains only about 4%.
- The epilogues replace the BatchNorm, bias, ReLU and residual-add kernels with about 3.1 ms of work. They still read and write every activation tensor once, so most of the memory traffic of those ops remains.
- Estimated traffic: the epilogues move about 792 MB per forward at batch 8. Divided by the 2.94 ms measured in an earlier profile session, that is about 269 GB/s, above the roughly 188 GB/s read rate measured on this GPU in a separate project. Part of the traffic is therefore probably served from L2 (inferred, not measured with Nsight Compute).
- At batch 1, GPU-busy time is within 3% of wall time for eager, so batch 1 is not launch-bound here. Its small gain comes from less GPU work.
- Single profiled captures carry about 2% noise (convolution time differs between variants that run identical convolutions). Use these numbers for proportions, not exact savings.

## Prediction ledger

Predictions were written before each run.

| Prediction | Result | Verdict |
|---|---|---|
| `fold` 5 to 25% faster than eager at batch 8 | 6.0% less time in the first runs; 4.0% in the final runs | Right at first, borderline in the final runs |
| `kernel` 3 to 10% faster than `fold` at batch 8 | 10.8% less time | Wrong (slightly above) |
| Batch-1 differences within noise | `kernel` 4 to 5% faster than eager, spread under 1% | Wrong |
| `fold` swaps BatchNorm kernels for bias-add kernels one for one | 53 replaced by 53 | Right |
| Batch 1 is launch-bound | GPU-busy was 97% of wall | Not supported |
| Epilogue is DRAM-bandwidth-bound | about 269 GB/s effective, above the DRAM read rate | Not supported (likely partly L2-served, inferred) |
| First `compile` row was confounded by recompiling in one process | Isolated runs gave about 21 ms against the earlier 16.7 ms | Confounded; the cause of the old number is unexplained |
| Final run: `kernel` 1.15 to 1.20x (FP32) and 1.20 to 1.28x (TF32) at batch 8 | 1.17x and 1.24x | Right |
| Final run: `compile` 0.92 to 0.98x at batch 8 (FP32) | 0.95x | Right (range set after the isolated runs) |
| Final run: run-to-run spread under 3% | 0.7 to 2.6% | Right |

## Limitations

- One GPU, a power-limited laptop part; batch sizes 1 and 8 only; 224x224 input.
- Random weights. Nothing here says anything about accuracy.
- The custom kernel is a plain one-element-per-thread loop. It is not tuned and was not profiled with Nsight Compute.
- Inference only, with BatchNorm in eval mode; the fold is invalid in training mode.
- FP32 only (strict or TF32); no FP16, INT8, `channels_last` or CUDA Graphs.
- The `compile` row is a single configuration, as described above.
- The profile breakdown and the traffic estimate come from separate sessions from the latency table, so their absolute numbers do not line up with it.

## Reproduce

~~~bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
~~~

`run_all.sh` runs the tests, then 3 FP32 and 3 TF32 benchmark runs, the profile and the tables (about 15 to 20 minutes). It stops at the first failure. Needs a CUDA GPU and a CUDA toolkit matching the PyTorch build (tested with nvcc 12.8). It unsets `PYTHONPATH` and disables pytest plugin autoload, because a sourced ROS 2 environment otherwise breaks pytest inside the venv. Results go to `results_summary/` (not committed); `reference_results/` is the snapshot behind the tables above.

Individual pieces:

~~~bash
python -m pytest -q thunder_fusion/tests
python -m thunder_fusion.benchmarks.bench --compile --batches 8
python -m thunder_fusion.benchmarks.profile_ops --batch 8
python scripts/make_tables.py results_summary
~~~

## Layout

~~~
thunder_fusion/
  kernels/fused_epilogue.cu    CUDA epilogue kernels (bias+ReLU, bias+residual+ReLU)
  kernels/ops.py               JIT build and Python wrappers (a build failure raises; no fallback)
  models/resnet50_baseline.py  torchvision ResNet50, seeded, randomised BN statistics
  models/resnet50_fused.py     BatchNorm fold and epilogue replacement
  benchmarks/                  bench.py, profile_ops.py, epilogue_traffic.py
  tests/test_fused.py          kernel vs reference, model vs eager, kernel call counts
scripts/make_tables.py         tables from the benchmark JSON files
run_all.sh                     full pipeline
reference_results/             committed snapshot: JSON from all 12 runs, tables, profiles, environment
~~~

The package was previously named `part_g_resnet50_bottleneck`.
