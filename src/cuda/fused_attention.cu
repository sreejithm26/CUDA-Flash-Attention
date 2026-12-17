#include "common.cuh"
#include "attention_api.h"

// Phase 04: Single-kernel fused attention.
// One threadblock (128 threads) computes one query row (bh, row).
// Streams through K and V rows one by one using online softmax,
// completely avoiding materializing the N x N matrix in global memory.
template <typename T, int BLOCK_THREADS = 128, int MAX_CHUNKS = 4>
__global__ void fused_attention_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O,
    int N,
    int d,
    float scale) {
    int bh = blockIdx.y;
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= N) return;

    const T* q_row = Q + (static_cast<size_t>(bh) * N + row) * d;
    const T* k_base = K + static_cast<size_t>(bh) * N * d;
    const T* v_base = V + static_cast<size_t>(bh) * N * d;
    T* o_row = O + (static_cast<size_t>(bh) * N + row) * d;

    float q_reg[MAX_CHUNKS];
    float o_reg[MAX_CHUNKS];

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int k_idx = tid + c * BLOCK_THREADS;
        q_reg[c] = (k_idx < d) ? to_float(q_row[k_idx]) : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (int j = 0; j < N; ++j) {
        const T* k_row = k_base + static_cast<size_t>(j) * d;
        const T* v_row = v_base + static_cast<size_t>(j) * d;

        float partial = 0.0f;
        #pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            int k_idx = tid + c * BLOCK_THREADS;
            if (k_idx < d) {
                partial += q_reg[c] * to_float(k_row[k_idx]);
            }
        }

        float score = block_reduce_sum(partial) * scale;

        float m_new = fmaxf(m_prev, score);
        float alpha = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);
        float p_j = expf(score - m_new);
        l_prev = alpha * l_prev + p_j;
        m_prev = m_new;

        #pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            int k_idx = tid + c * BLOCK_THREADS;
            if (k_idx < d) {
                o_reg[c] = alpha * o_reg[c] + p_j * to_float(v_row[k_idx]);
            }
        }
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        int k_idx = tid + c * BLOCK_THREADS;
        if (k_idx < d) {
            o_row[k_idx] = from_float<T>(o_reg[c] * inv_l);
        }
    }
}

template <typename T>
void launch_fused_attention(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    int B,
    int H,
    int N,
    int d,
    cudaStream_t stream) {
    if (d > 512) {
        fprintf(stderr, "fused_attention_kernel supports d <= 512, got %d\n", d);
        exit(EXIT_FAILURE);
    }
    int BH = B * H;
    float scale = 1.0f / sqrtf(static_cast<float>(d));
    dim3 grid(N, BH);
    dim3 block(128);

    if (d <= 128) {
        fused_attention_kernel<T, 128, 1><<<grid, block, 0, stream>>>(Q, K, V, O, N, d, scale);
    } else if (d <= 256) {
        fused_attention_kernel<T, 128, 2><<<grid, block, 0, stream>>>(Q, K, V, O, N, d, scale);
    } else {
        fused_attention_kernel<T, 128, 4><<<grid, block, 0, stream>>>(Q, K, V, O, N, d, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

template void launch_fused_attention<float>(
    const float*, const float*, const float*, float*, int, int, int, int, cudaStream_t);

template void launch_fused_attention<__half>(
    const __half*, const __half*, const __half*, __half*, int, int, int, int, cudaStream_t);
