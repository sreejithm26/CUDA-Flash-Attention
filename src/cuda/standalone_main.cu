#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include "common.cuh"
#include "attention_api.h"

static void cpu_reference_attention(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    std::vector<float>& O,
    int B, int H, int N, int d) {
    float scale = 1.0f / std::sqrt(static_cast<float>(d));
    int BH = B * H;
    std::vector<float> scores(N);

    for (int bh = 0; bh < BH; ++bh) {
        for (int i = 0; i < N; ++i) {
            float max_s = -INFINITY;
            for (int j = 0; j < N; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < d; ++k) {
                    dot += Q[(bh * N + i) * d + k] * K[(bh * N + j) * d + k];
                }
                scores[j] = dot * scale;
                if (scores[j] > max_s) max_s = scores[j];
            }
            float sum_exp = 0.0f;
            for (int j = 0; j < N; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum_exp += scores[j];
            }
            for (int k = 0; k < d; ++k) {
                float acc = 0.0f;
                for (int j = 0; j < N; ++j) {
                    acc += (scores[j] / sum_exp) * V[(bh * N + j) * d + k];
                }
                O[(bh * N + i) * d + k] = acc;
            }
        }
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > m) m = diff;
    }
    return m;
}

int main(int argc, char** argv) {
    int B = 2, H = 8, N = 512, d = 64, Br = 32, Bc = 32;
    std::string mode = "all";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--B") == 0 && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--H") == 0 && i + 1 < argc) H = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--N") == 0 && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--d") == 0 && i + 1 < argc) d = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--Br") == 0 && i + 1 < argc) Br = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--Bc") == 0 && i + 1 < argc) Bc = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
    }

    size_t num_elems = static_cast<size_t>(B) * H * N * d;
    size_t bytes = num_elems * sizeof(float);

    std::vector<float> h_Q(num_elems), h_K(num_elems), h_V(num_elems);
    std::vector<float> h_O_naive(num_elems), h_O_fused(num_elems), h_O_tiled(num_elems), h_O_ref(num_elems);

    srand(42);
    for (size_t i = 0; i < num_elems; ++i) {
        h_Q[i] = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
        h_K[i] = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
        h_V[i] = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
    }

    float *d_Q, *d_K, *d_V, *d_O;
    CUDA_CHECK(cudaMalloc(&d_Q, bytes));
    CUDA_CHECK(cudaMalloc(&d_K, bytes));
    CUDA_CHECK(cudaMalloc(&d_V, bytes));
    CUDA_CHECK(cudaMalloc(&d_O, bytes));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), bytes, cudaMemcpyHostToDevice));

    printf("Standalone CUDA Attention (B=%d, H=%d, N=%d, d=%d, Br=%d, Bc=%d)\n", B, H, N, d, Br, Bc);

    if (mode == "all" || mode == "naive") {
        NaiveKernelTimings timings{};
        launch_naive_attention<float>(d_Q, d_K, d_V, d_O, nullptr, nullptr, B, H, N, d, 0, &timings);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_O_naive.data(), d_O, bytes, cudaMemcpyDeviceToHost));
        printf("Naive timings (ms): QK=%.3f, Softmax=%.3f, PV=%.3f, Total=%.3f\n",
               timings.qk_scale_ms, timings.softmax_ms, timings.pv_ms, timings.total_ms);
    }

    if (mode == "all" || mode == "fused") {
        cudaEvent_t s, e;
        CUDA_CHECK(cudaEventCreate(&s));
        CUDA_CHECK(cudaEventCreate(&e));
        launch_fused_attention<float>(d_Q, d_K, d_V, d_O, B, H, N, d, 0); // warmup
        CUDA_CHECK(cudaEventRecord(s));
        launch_fused_attention<float>(d_Q, d_K, d_V, d_O, B, H, N, d, 0);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
        CUDA_CHECK(cudaMemcpy(h_O_fused.data(), d_O, bytes, cudaMemcpyDeviceToHost));
        printf("Fused time (ms): %.3f\n", ms);
        CUDA_CHECK(cudaEventDestroy(s));
        CUDA_CHECK(cudaEventDestroy(e));
    }

    if (mode == "all" || mode == "tiled") {
        cudaEvent_t s, e;
        CUDA_CHECK(cudaEventCreate(&s));
        CUDA_CHECK(cudaEventCreate(&e));
        launch_tiled_attention<float>(d_Q, d_K, d_V, d_O, B, H, N, d, Br, Bc, 0); // warmup
        CUDA_CHECK(cudaEventRecord(s));
        launch_tiled_attention<float>(d_Q, d_K, d_V, d_O, B, H, N, d, Br, Bc, 0);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
        CUDA_CHECK(cudaMemcpy(h_O_tiled.data(), d_O, bytes, cudaMemcpyDeviceToHost));
        printf("Tiled (%dx%d) time (ms): %.3f\n", Br, Bc, ms);
        CUDA_CHECK(cudaEventDestroy(s));
        CUDA_CHECK(cudaEventDestroy(e));
    }

    if (N <= 512 && mode == "all") {
        cpu_reference_attention(h_Q, h_K, h_V, h_O_ref, B, H, N, d);
        printf("Max Abs Error vs CPU Ref -> Naive: %.2e | Fused: %.2e | Tiled: %.2e\n",
               max_abs_diff(h_O_naive, h_O_ref),
               max_abs_diff(h_O_fused, h_O_ref),
               max_abs_diff(h_O_tiled, h_O_ref));
    }

    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O));
    return 0;
}
