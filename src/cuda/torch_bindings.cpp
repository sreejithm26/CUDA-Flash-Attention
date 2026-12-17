#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <tuple>
#include "attention_api.h"

static void check_inputs(const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Q, K, V must be contiguous");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4, "Q, K, V must be 4D (B, H, N, d)");
    TORCH_CHECK(Q.sizes() == K.sizes() && Q.sizes() == V.sizes(), "Q, K, V must have identical shapes");
    TORCH_CHECK(Q.scalar_type() == K.scalar_type() && Q.scalar_type() == V.scalar_type(),
                "Q, K, V must have the same dtype");
    TORCH_CHECK(Q.scalar_type() == torch::kFloat32 || Q.scalar_type() == torch::kFloat16,
                "Supported dtypes are float32 and float16");
}

torch::Tensor naive_attention_forward(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V) {
    check_inputs(Q, K, V);
    int B = static_cast<int>(Q.size(0));
    int H = static_cast<int>(Q.size(1));
    int N = static_cast<int>(Q.size(2));
    int d = static_cast<int>(Q.size(3));

    auto O = torch::empty_like(Q);
    auto buf_opts = Q.options().dtype(torch::kFloat32);
    auto S_buf = torch::empty({B, H, N, N}, buf_opts);
    auto P_buf = torch::empty({B, H, N, N}, buf_opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (Q.scalar_type() == torch::kFloat32) {
        launch_naive_attention<float>(
            Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
            O.data_ptr<float>(), S_buf.data_ptr<float>(), P_buf.data_ptr<float>(),
            B, H, N, d, stream, nullptr);
    } else {
        launch_naive_attention<__half>(
            reinterpret_cast<const __half*>(Q.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(K.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(V.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(O.data_ptr<at::Half>()),
            S_buf.data_ptr<float>(), P_buf.data_ptr<float>(),
            B, H, N, d, stream, nullptr);
    }
    return O;
}

std::tuple<torch::Tensor, float, float, float, float> naive_attention_profiled(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V) {
    check_inputs(Q, K, V);
    int B = static_cast<int>(Q.size(0));
    int H = static_cast<int>(Q.size(1));
    int N = static_cast<int>(Q.size(2));
    int d = static_cast<int>(Q.size(3));

    auto O = torch::empty_like(Q);
    auto buf_opts = Q.options().dtype(torch::kFloat32);
    auto S_buf = torch::empty({B, H, N, N}, buf_opts);
    auto P_buf = torch::empty({B, H, N, N}, buf_opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    NaiveKernelTimings timings{};

    if (Q.scalar_type() == torch::kFloat32) {
        launch_naive_attention<float>(
            Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
            O.data_ptr<float>(), S_buf.data_ptr<float>(), P_buf.data_ptr<float>(),
            B, H, N, d, stream, &timings);
    } else {
        launch_naive_attention<__half>(
            reinterpret_cast<const __half*>(Q.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(K.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(V.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(O.data_ptr<at::Half>()),
            S_buf.data_ptr<float>(), P_buf.data_ptr<float>(),
            B, H, N, d, stream, &timings);
    }
    return std::make_tuple(O, timings.qk_scale_ms, timings.softmax_ms, timings.pv_ms, timings.total_ms);
}

torch::Tensor fused_attention_forward(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V) {
    check_inputs(Q, K, V);
    int B = static_cast<int>(Q.size(0));
    int H = static_cast<int>(Q.size(1));
    int N = static_cast<int>(Q.size(2));
    int d = static_cast<int>(Q.size(3));

    auto O = torch::empty_like(Q);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (Q.scalar_type() == torch::kFloat32) {
        launch_fused_attention<float>(
            Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
            O.data_ptr<float>(), B, H, N, d, stream);
    } else {
        launch_fused_attention<__half>(
            reinterpret_cast<const __half*>(Q.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(K.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(V.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(O.data_ptr<at::Half>()),
            B, H, N, d, stream);
    }
    return O;
}

torch::Tensor tiled_attention_forward(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V,
    int Br,
    int Bc) {
    check_inputs(Q, K, V);
    int B = static_cast<int>(Q.size(0));
    int H = static_cast<int>(Q.size(1));
    int N = static_cast<int>(Q.size(2));
    int d = static_cast<int>(Q.size(3));

    auto O = torch::empty_like(Q);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (Q.scalar_type() == torch::kFloat32) {
        launch_tiled_attention<float>(
            Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
            O.data_ptr<float>(), B, H, N, d, Br, Bc, stream);
    } else {
        launch_tiled_attention<__half>(
            reinterpret_cast<const __half*>(Q.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(K.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(V.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(O.data_ptr<at::Half>()),
            B, H, N, d, Br, Bc, stream);
    }
    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("naive_attention", &naive_attention_forward, "Naive multi-kernel CUDA attention");
    m.def("naive_attention_profiled", &naive_attention_profiled, "Naive multi-kernel CUDA attention with per-kernel timing");
    m.def("fused_attention", &fused_attention_forward, "Fused single-kernel CUDA attention");
    m.def("tiled_attention", &tiled_attention_forward, "Tiled online-softmax CUDA attention",
          py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("Br") = 32, py::arg("Bc") = 32);
}
