"""JIT-built CUDA epilogue kernels. A build failure raises; there is no fallback."""
import os
from torch.utils.cpp_extension import load

_ext = None


def _load():
    global _ext
    if _ext is None:
        src = os.path.join(os.path.dirname(__file__), "fused_epilogue.cu")
        _ext = load(
            name="thunder_epilogue",
            sources=[src],
            extra_cuda_cflags=["-O3"],
            verbose=bool(os.environ.get("THUNDER_VERBOSE_BUILD")),
        )
    return _ext


def bias_relu_(y, bias):
    """In place: y = relu(y + bias[c]). y is NCHW float32 CUDA, contiguous."""
    return _load().bias_relu_(y, bias)


def bias_add_relu_(y, bias, res):
    """In place: y = relu(y + bias[c] + res)."""
    return _load().bias_add_relu_(y, bias, res)
