#include "common.cuh"
#include "attention_api.h"

template <typename T>
__global__ void qk_scale_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    float* __restrict__ S,
    int N,
    int d,
    float scale) {
    int bh = blockIdx.z;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) return;

    const T* q_row = Q + (static_cast<size_t>(bh) * N + row) * d;
    const T* k_row = K + (static_cast<size_t>(bh) * N + col) * d;

    float acc = 0.0f;
    for (int i = 0; i < d; ++i) {
        acc += to_float(q_row[i]) * to_float(k_row[i]);
    }
    S[(static_cast<size_t>(bh) * N + row) * N + col] = acc * scale;
}

__global__ void row_softmax_kernel(
    const float* __restrict__ S,
    float* __restrict__ P,
    int N) {
    int bh = blockIdx.y;
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* s_row = S + (static_cast<size_t>(bh) * N + row) * N;
    float* p_row = P + (static_cast<size_t>(bh) * N + row) * N;

    float local_max = -INFINITY;
    for (int col = tid; col < N; col += blockDim.x) {
        local_max = fmaxf(local_max, s_row[col]);
    }
    float row_max = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        float val = expf(s_row[col] - row_max);
        p_row[col] = val;
        local_sum += val;
    }
    float row_sum = block_reduce_sum(local_sum);

    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        p_row[col] *= inv_sum;
    }
}

template <typename T>
__global__ void pv_matmul_kernel(
    const float* __restrict__ P,
    const T* __restrict__ V,
    T* __restrict__ O,
    int N,
    int d) {
    int bh = blockIdx.z;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= d) return;

    const float* p_row = P + (static_cast<size_t>(bh) * N + row) * N;
    const T* v_base = V + static_cast<size_t>(bh) * N * d + col;

    float acc = 0.0f;
    for (int j = 0; j < N; ++j) {
        acc += p_row[j] * to_float(v_base[static_cast<size_t>(j) * d]);
    }
    O[(static_cast<size_t>(bh) * N + row) * d + col] = from_float<T>(acc);
}

template <typename T>
void launch_naive_attention(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    float* S_buf,
    float* P_buf,
    int B,
    int H,
    int N,
    int d,
    cudaStream_t stream,
    NaiveKernelTimings* timings) {
    int BH = B * H;
    float scale = 1.0f / sqrtf(static_cast<float>(d));

    bool own_buf = false;
    if (S_buf == nullptr || P_buf == nullptr) {
        size_t mat_bytes = static_cast<size_t>(BH) * N * N * sizeof(float);
        CUDA_CHECK(cudaMalloc(&S_buf, mat_bytes));
        CUDA_CHECK(cudaMalloc(&P_buf, mat_bytes));
        own_buf = true;
    }

    cudaEvent_t e0, e1, e2, e3;
    if (timings != nullptr) {
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventCreate(&e2));
        CUDA_CHECK(cudaEventCreate(&e3));
        CUDA_CHECK(cudaEventRecord(e0, stream));
    }

    dim3 block_qk(16, 16);
    dim3 grid_qk(CEIL_DIV(N, 16), CEIL_DIV(N, 16), BH);
    qk_scale_kernel<T><<<grid_qk, block_qk, 0, stream>>>(Q, K, S_buf, N, d, scale);
    CUDA_CHECK(cudaGetLastError());

    if (timings != nullptr) {
        CUDA_CHECK(cudaEventRecord(e1, stream));
    }

    dim3 block_sm(256);
    dim3 grid_sm(N, BH);
    row_softmax_kernel<<<grid_sm, block_sm, 0, stream>>>(S_buf, P_buf, N);
    CUDA_CHECK(cudaGetLastError());

    if (timings != nullptr) {
        CUDA_CHECK(cudaEventRecord(e2, stream));
    }

    dim3 block_pv(16, 16);
    dim3 grid_pv(CEIL_DIV(d, 16), CEIL_DIV(N, 16), BH);
    pv_matmul_kernel<T><<<grid_pv, block_pv, 0, stream>>>(P_buf, V, O, N, d);
    CUDA_CHECK(cudaGetLastError());

    if (timings != nullptr) {
        CUDA_CHECK(cudaEventRecord(e3, stream));
        CUDA_CHECK(cudaEventSynchronize(e3));
        CUDA_CHECK(cudaEventElapsedTime(&timings->qk_scale_ms, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&timings->softmax_ms, e1, e2));
        CUDA_CHECK(cudaEventElapsedTime(&timings->pv_ms, e2, e3));
        CUDA_CHECK(cudaEventElapsedTime(&timings->total_ms, e0, e3));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaEventDestroy(e2));
        CUDA_CHECK(cudaEventDestroy(e3));
    }

    if (own_buf) {
        CUDA_CHECK(cudaFree(S_buf));
        CUDA_CHECK(cudaFree(P_buf));
    }
}

template void launch_naive_attention<float>(
    const float*, const float*, const float*, float*, float*, float*,
    int, int, int, int, cudaStream_t, NaiveKernelTimings*);

template void launch_naive_attention<__half>(
    const __half*, const __half*, const __half*, __half*, float*, float*,
    int, int, int, int, cudaStream_t, NaiveKernelTimings*);
