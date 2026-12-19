"""Latency benchmark: eager torchvision ResNet50 vs BN-folded vs BN-folded + CUDA epilogue.

Timing: CUDA events around `iters` back-to-back forwards, median over `repeats`,
variants interleaved inside every repeat. Every variant is checked against eager first.
"""
import argparse
import glob
import json
import platform
import statistics
import subprocess
import time

import torch
from torch.profiler import ProfilerActivity, profile

from thunder_fusion.models.resnet50_baseline import get_resnet50_baseline
from thunder_fusion.models.resnet50_fused import build_fused_resnet50


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def environment(args):
    ac = None
    for p in glob.glob("/sys/class/power_supply/A*/online"):
        ac = open(p).read().strip() == "1"
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0),
        "driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "nvcc": sh("nvcc --version | tail -1"),
        "ac_power": ac,
        "power_profile": sh("powerprofilesctl get"),
        "tf32": args.tf32,
        "cudnn_benchmark": True,
        "warmup": args.warmup, "iters": args.iters, "repeats": args.repeats,
        "weights": "random (seed 0), BN statistics randomised; latency only, not accuracy",
    }


def time_once(model, x, iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        model(x)
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / iters


def count_kernels(model, x):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model(x)
        torch.cuda.synchronize()
    n = 0
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA and not ev.name.startswith(("Memcpy", "Memset")):
            n += 1
    return n, prof.key_averages().table(sort_by="cuda_time_total", row_limit=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--compile", action="store_true", help="add torch.compile reference row")
    ap.add_argument("--out", default="results_summary/bench.json")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    tol = 2e-2 if args.tf32 else 1e-3

    base = get_resnet50_baseline("cuda", seed=0)
    rows, tables = [], {}
    with torch.inference_mode():
        for bs in args.batches:
            g = torch.Generator(device="cuda").manual_seed(1)
            x = torch.randn(bs, 3, 224, 224, device="cuda", generator=g)
            variants = {
                "eager": base,
                "fold": build_fused_resnet50(base, "fold"),
                "kernel": build_fused_resnet50(base, "kernel"),
            }
            if args.compile:
                torch._dynamo.reset()
                variants["compile"] = torch.compile(base, dynamic=False)
            ref = base(x)
            info = {}
            for name, m in variants.items():
                for _ in range(args.warmup):
                    m(x)
                torch.cuda.synchronize()
                d = ((m(x) - ref).abs().max() / ref.abs().max()).item()
                if d > tol:
                    raise SystemExit(f"{name} bs={bs}: rel diff {d:.2e} > {tol:.0e}; refusing to time")
                torch.cuda.reset_peak_memory_stats()
                m(x)
                torch.cuda.synchronize()
                k, table = count_kernels(m, x)
                info[name] = {"rel_diff": d, "peak_mem_MB": torch.cuda.max_memory_allocated() / 2**20, "cuda_kernels": k}
                tables[f"bs{bs}_{name}"] = table
            samples = {n: [] for n in variants}
            for _ in range(args.repeats):
                for name, m in variants.items():
                    samples[name].append(time_once(m, x, args.iters))
            for name in variants:
                s = samples[name]
                med = statistics.median(s)
                rows.append({"batch": bs, "variant": name, "median_ms": med, "min_ms": min(s), "max_ms": max(s),
                             "img_per_s": bs * 1000 / med, **info[name]})
            del variants

    out = {"environment": environment(args), "results": rows}
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    open(args.out.replace(".json", "_profiler_tables.txt"), "w").write(
        "\n\n".join(f"===== {k}\n{v}" for k, v in tables.items()))
    print(f"{'bs':>3} {'variant':8} {'median ms':>10} {'min':>8} {'max':>8} {'img/s':>9} {'kernels':>8} {'MB':>7} {'rel diff':>9}")
    for r in rows:
        print(f"{r['batch']:>3} {r['variant']:8} {r['median_ms']:>10.3f} {r['min_ms']:>8.3f} {r['max_ms']:>8.3f} "
              f"{r['img_per_s']:>9.1f} {r['cuda_kernels']:>8} {r['peak_mem_MB']:>7.0f} {r['rel_diff']:>9.1e}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
