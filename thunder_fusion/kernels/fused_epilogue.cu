// Fused conv epilogues for NCHW float32 tensors (in place on the conv output):
//   bias_relu_(y, bias)           : y = relu(y + bias[c])
//   bias_add_relu_(y, bias, res)  : y = relu(y + bias[c] + res)
// The conv itself stays in cuDNN; BatchNorm is folded into the conv weights
// and bias on the Python side, so each epilogue replaces 2-3 elementwise passes.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kThreads = 256;

template <bool kResidual>
__global__ void epilogue_kernel(float* __restrict__ y, const float* __restrict__ bias,
                                const float* __restrict__ res, int C, int HW) {
    // blockIdx.x selects one (n, c) plane, blockIdx.y a chunk of that plane.
    const int c = blockIdx.x % C;
    const int p = blockIdx.y * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    const long long i = static_cast<long long>(blockIdx.x) * HW + p;
    float v = y[i] + bias[c];
    if (kResidual) v += res[i];
    y[i] = v > 0.f ? v : 0.f;
}

void check_input(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous (NCHW)");
}

torch::Tensor run(torch::Tensor y, torch::Tensor bias, torch::Tensor res, bool use_res) {
    check_input(y, "y");
    check_input(bias, "bias");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D (N, C, H, W)");
    TORCH_CHECK(bias.numel() == y.size(1), "bias must have C elements");
    TORCH_CHECK(bias.device() == y.device(), "bias and y must be on the same device");
    if (use_res) {
        check_input(res, "res");
        TORCH_CHECK(res.sizes() == y.sizes(), "res must have the same shape as y");
        TORCH_CHECK(res.device() == y.device(), "res and y must be on the same device");
    }
    const int N = static_cast<int>(y.size(0));
    const int C = static_cast<int>(y.size(1));
    const int HW = static_cast<int>(y.size(2) * y.size(3));
    if (y.numel() == 0) return y;

    c10::cuda::CUDAGuard guard(y.device());
    const dim3 grid(N * C, (HW + kThreads - 1) / kThreads);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (use_res) {
        epilogue_kernel<true><<<grid, kThreads, 0, stream>>>(
            y.data_ptr<float>(), bias.data_ptr<float>(), res.data_ptr<float>(), C, HW);
    } else {
        epilogue_kernel<false><<<grid, kThreads, 0, stream>>>(
            y.data_ptr<float>(), bias.data_ptr<float>(), nullptr, C, HW);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

}  // namespace

torch::Tensor bias_relu_(torch::Tensor y, torch::Tensor bias) {
    return run(y, bias, torch::Tensor(), false);
}

torch::Tensor bias_add_relu_(torch::Tensor y, torch::Tensor bias, torch::Tensor res) {
    return run(y, bias, res, true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bias_relu_", &bias_relu_, "y = relu(y + bias) in place");
    m.def("bias_add_relu_", &bias_add_relu_, "y = relu(y + bias + res) in place");
}
