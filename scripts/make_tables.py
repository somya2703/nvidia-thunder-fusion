#!/usr/bin/env python3
"""Median-of-runs tables from bench_<mode>_bs<B>_run<i>.json files in one directory."""
import collections
import glob
import json
import os
import re
import statistics
import sys

d = sys.argv[1]
data = collections.defaultdict(lambda: collections.defaultdict(list))  # (mode, bs) -> variant -> rows
envs = {}
for f in sorted(glob.glob(os.path.join(d, "bench_*_bs*_run*.json"))):
    m = re.search(r"bench_(fp32|tf32)_bs(\d+)_run(\d+)\.json", os.path.basename(f))
    if not m:
        continue
    j = json.load(open(f))
    envs[(m[1], int(m[2]), int(m[3]))] = j["environment"]
    for r in j["results"]:
        data[(m[1], int(m[2]))][r["variant"]].append(r)

if not data:
    sys.exit("no benchmark files found")

for mode in ("fp32", "tf32"):
    keys = sorted(k for k in data if k[0] == mode)
    if not keys:
        continue
    print(f"\n### {'Strict FP32' if mode == 'fp32' else 'TF32 enabled'} (median of runs; spread = max/min of run medians)\n")
    print("| Batch | Variant | Median ms | Run spread | vs eager | img/s | CUDA kernels | Peak MB | Rel. diff to eager |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, bs in keys:
        eager = statistics.median(r["median_ms"] for r in data[(mode, bs)]["eager"])
        for v in ("eager", "fold", "kernel", "compile"):
            rows = data[(mode, bs)].get(v)
            if not rows:
                continue
            ms = [r["median_ms"] for r in rows]
            med = statistics.median(ms)
            print(f"| {bs} | {v} | {med:.3f} | {100 * (max(ms) / min(ms) - 1):.1f}% ({len(ms)} runs) | {eager / med:.2f}x | "
                  f"{bs * 1000 / med:.0f} | {statistics.median(r['cuda_kernels'] for r in rows):.0f} | "
                  f"{statistics.median(r['peak_mem_MB'] for r in rows):.0f} | {max(r['rel_diff'] for r in rows):.1e} |")
e = next(iter(envs.values()))
print("\nEnvironment:", {k: e[k] for k in ("gpu", "driver", "torch", "torch_cuda", "cudnn", "ac_power", "power_profile")})
ts = sorted(v["timestamp"] for v in envs.values())
print("Run timestamps:", ts[0], "to", ts[-1])
