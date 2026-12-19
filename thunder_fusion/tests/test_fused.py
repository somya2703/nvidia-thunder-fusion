import pytest
import torch
import torch.nn as nn

from thunder_fusion.kernels import ops
from thunder_fusion.models.resnet50_baseline import get_resnet50_baseline
from thunder_fusion.models.resnet50_fused import build_fused_resnet50

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

SHAPES = [(2, 5, 7, 3), (2, 64, 56, 56), (1, 2048, 7, 7), (3, 17, 300, 1)]


@pytest.fixture(autouse=True)
def strict_fp32():
    prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev


@pytest.fixture(scope="module")
def baseline():
    return get_resnet50_baseline("cuda", seed=0)


@pytest.fixture(scope="module")
def x():
    g = torch.Generator(device="cuda").manual_seed(1)
    return torch.randn(4, 3, 224, 224, device="cuda", generator=g)


def rel_diff(a, ref):
    assert torch.isfinite(ref).all() and torch.isfinite(a).all()
    return ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()


@pytest.mark.parametrize("shape", SHAPES)
def test_bias_relu_matches_reference(shape):
    N, C, H, W = shape
    y = torch.randn(shape, device="cuda")
    bias = torch.randn(C, device="cuda")
    ref = torch.relu(y + bias.view(1, C, 1, 1))
    out = ops.bias_relu_(y.clone(), bias)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("shape", SHAPES)
def test_bias_add_relu_matches_reference(shape):
    N, C, H, W = shape
    y = torch.randn(shape, device="cuda")
    res = torch.randn(shape, device="cuda")
    bias = torch.randn(C, device="cuda")
    ref = torch.relu(y + bias.view(1, C, 1, 1) + res)
    out = ops.bias_add_relu_(y.clone(), bias, res)
    assert torch.equal(out, ref)


def test_kernel_rejects_bad_input():
    bias = torch.randn(4, device="cuda")
    with pytest.raises(RuntimeError):
        ops.bias_relu_(torch.randn(2, 4, 8, 8, device="cuda").half(), bias)
    with pytest.raises(RuntimeError):
        ops.bias_relu_(torch.randn(2, 8, 8, 4, device="cuda").permute(0, 3, 1, 2), bias)  # non-contiguous
    with pytest.raises(RuntimeError):
        ops.bias_relu_(torch.randn(2, 5, 8, 8, device="cuda"), bias)  # wrong C


@pytest.mark.parametrize("mode", ["fold", "kernel"])
def test_model_matches_baseline(baseline, x, mode):
    fused = build_fused_resnet50(baseline, mode)
    with torch.inference_mode():
        ref = baseline(x)
        out = fused(x)
    d = rel_diff(out, ref)
    print(f"\n[{mode}] max|diff|/max|ref| = {d:.3e}  (max abs diff {(out - ref).abs().max().item():.3e})")
    assert d < 1e-3


def test_no_batchnorm_left(baseline):
    fused = build_fused_resnet50(baseline, "kernel")
    assert not any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())


def test_kernel_mode_really_calls_the_kernels(baseline, x, monkeypatch):
    calls = {"bias_relu": 0, "bias_add_relu": 0}
    real_a, real_b = ops.bias_relu_, ops.bias_add_relu_

    def a(*args):
        calls["bias_relu"] += 1
        return real_a(*args)

    def b(*args):
        calls["bias_add_relu"] += 1
        return real_b(*args)

    monkeypatch.setattr(ops, "bias_relu_", a)
    monkeypatch.setattr(ops, "bias_add_relu_", b)
    fused = build_fused_resnet50(baseline, "kernel")
    with torch.inference_mode():
        fused(x)
    # stem (1) + conv1, conv2 of 16 bottlenecks (32); conv3 of 16 bottlenecks
    assert calls == {"bias_relu": 33, "bias_add_relu": 16}


def test_fold_mode_does_not_call_the_kernels(baseline, x, monkeypatch):
    def boom(*args):
        raise AssertionError("kernel called in fold mode")

    monkeypatch.setattr(ops, "bias_relu_", boom)
    monkeypatch.setattr(ops, "bias_add_relu_", boom)
    fused = build_fused_resnet50(baseline, "fold")
    with torch.inference_mode():
        fused(x)
