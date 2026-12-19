"""GPU time per forward by kernel category, averaged over --iters profiled forwards."""
import argparse
import collections
import statistics

import torch
from torch.profiler import ProfilerActivity, profile

from thunder_fusion.benchmarks.bench import time_once
from thunder_fusion.models.resnet50_baseline import get_resnet50_baseline
from thunder_fusion.models.resnet50_fused import build_fused_resnet50


def category(name):
    n = name.lower()
    if "epilogue_kernel" in n:
        return "epilogue (ours)"
    if "bn_fw_inf" in n:
        return "batchnorm"
    if "elementwise" in n:
        return "elementwise (bias/add/relu)"
    if any(s in n for s in ("conv", "gemm", "winograd", "cudnn", "xmma", "cutlass")):
        return "conv/gemm"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--tf32", action="store_true")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    N = args.iters

    base = get_resnet50_baseline("cuda", seed=0)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(args.batch, 3, 224, 224, device="cuda", generator=g)
    variants = {"eager": base, "fold": build_fused_resnet50(base, "fold"),
                "kernel": build_fused_resnet50(base, "kernel")}
    print(f"batch {args.batch}, tf32={args.tf32}, {N} profiled forwards per variant")
    with torch.inference_mode():
        for name, m in variants.items():
            for _ in range(30):
                m(x)
            torch.cuda.synchronize()
            wall = statistics.median(time_once(m, x, 50) for _ in range(5))
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(N):
                    m(x)
                torch.cuda.synchronize()
            t, c, other = collections.defaultdict(float), collections.defaultdict(float), collections.defaultdict(float)
            for ev in prof.events():
                if ev.device_type == torch.autograd.DeviceType.CUDA and not ev.name.startswith(("Memcpy", "Memset")):
                    k, ms = category(ev.name), ev.time_range.elapsed_us() / 1000 / N
                    t[k] += ms
                    c[k] += 1 / N
                    if k == "other":
                        other[ev.name[:70]] += ms
            print(f"\n{name:7} wall {wall:.3f} ms | GPU-busy {sum(t.values()):.3f} ms | kernels {sum(c.values()):.0f}")
            for k in sorted(t, key=t.get, reverse=True):
                print(f"   {k:28} {t[k]:8.3f} ms {c[k]:6.1f} kernels")
            for k in sorted(other, key=other.get, reverse=True)[:3]:
                print(f"      other: {other[k]:.3f} ms  {k}")


if __name__ == "__main__":
    main()
