"""Bytes moved by the custom epilogue kernels in one forward (read + write, plus residual read)."""
import argparse

import torch

from thunder_fusion.kernels import ops
from thunder_fusion.models.resnet50_baseline import get_resnet50_baseline
from thunder_fusion.models.resnet50_fused import build_fused_resnet50

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--ms", type=float, required=True, help="epilogue GPU time per forward (ms) from profile_ops")
args = ap.parse_args()

total = {"bytes": 0, "calls": 0}
real_a, real_b = ops.bias_relu_, ops.bias_add_relu_


def a(y, bias):
    total["bytes"] += 2 * y.numel() * 4
    total["calls"] += 1
    return real_a(y, bias)


def b(y, bias, res):
    total["bytes"] += 3 * y.numel() * 4
    total["calls"] += 1
    return real_b(y, bias, res)


ops.bias_relu_, ops.bias_add_relu_ = a, b
m = build_fused_resnet50(get_resnet50_baseline("cuda", 0), "kernel")
x = torch.randn(args.batch, 3, 224, 224, device="cuda")
with torch.inference_mode():
    m(x)
gb = total["bytes"] / 1e9
print(f"batch {args.batch}: {total['calls']} epilogue calls, {gb * 1000:.1f} MB moved, "
      f"{gb / (args.ms / 1000):.0f} GB/s effective at {args.ms} ms (bias reads ignored)")
