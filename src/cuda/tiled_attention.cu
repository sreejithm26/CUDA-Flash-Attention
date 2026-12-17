#include "common.cuh"
#include "attention_api.h"

// Phase 05 & 06: FlashAttention-style tiled attention with online softmax.
// Supports configurable (Br, Bc) tile sizes in {16, 32, 64} and FP32/FP16.
// Each threadblock processes one (Br x d) query block across all (Bc x d) K/V blocks.
// Each row of Q is owned by THREADS_PER_ROW = BLOCK_THREADS / Br contiguous threads
// within a single warp, enabling register-only sub-warp shuffle reductions.
template <typename T, int Br, int Bc, int D_CAP, int BLOCK_THREADS = 256>
__global__ void tiled_attention_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O,
    int N,
    int d,
    float scale,
    int kv_stride,
    int s_stride,
    size_t s_byte_offset) {
    constexpr int THREADS_PER_ROW = BLOCK_THREADS / Br;
    constexpr int D_PER_THREAD = D_CAP / THREADS_PER_ROW;
    static_assert(THREADS_PER_ROW <= 32 && (THREADS_PER_ROW & (THREADS_PER_ROW - 1)) == 0,
                  "THREADS_PER_ROW must be a power of 2 <= 32");

    extern __shared__ char smem_raw[];
    T* K_tile = reinterpret_cast<T*>(smem_raw);
    T* V_tile = K_tile + Bc * kv_stride;
    float* S_tile = reinterpret_cast<float*>(smem_raw + s_byte_offset);

    int bh = blockIdx.y;
    int q_start = blockIdx.x * Br;
    int tid = threadIdx.x;
    int row = tid / THREADS_PER_ROW;
    int lane = tid % THREADS_PER_ROW;
    int q_row = q_start + row;

    float q_reg[D_PER_THREAD];
    float o_reg[D_PER_THREAD];

    const T* q_ptr = Q + (static_cast<size_t>(bh) * N + q_row) * d;
    #pragma unroll
    for (int c = 0; c < D_PER_THREAD; ++c) {
        int k_col = lane + c * THREADS_PER_ROW;
        q_reg[c] = (q_row < N && k_col < d) ? to_float(q_ptr[k_col]) : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    int total_kv_elems = Bc * d;
    for (int kv_start = 0; kv_start < N; kv_start += Bc) {
        int tile_kv_len = min(Bc, N - kv_start);

        // Coalesced global-to-shared load for K and V tiles
        for (int idx = tid; idx < total_kv_elems; idx += BLOCK_THREADS) {
            int kv_r = idx / d;
            int kv_c = idx % d;
            int global_kv_r = kv_start + kv_r;
            if (global_kv_r < N) {
                size_t g_idx = (static_cast<size_t>(bh) * N + global_kv_r) * d + kv_c;
                K_tile[kv_r * kv_stride + kv_c] = K[g_idx];
                V_tile[kv_r * kv_stride + kv_c] = V[g_idx];
            } else {
                K_tile[kv_r * kv_stride + kv_c] = from_float<T>(0.0f);
                V_tile[kv_r * kv_stride + kv_c] = from_float<T>(0.0f);
            }
        }
        __syncthreads();

        // 1. Compute scaled Q * K^T tile scores into S_tile[row][0..tile_kv_len-1]
        for (int j = 0; j < tile_kv_len; ++j) {
            const T* k_smem = K_tile + j * kv_stride;
            float partial = 0.0f;
            #pragma unroll
            for (int c = 0; c < D_PER_THREAD; ++c) {
                int k_col = lane + c * THREADS_PER_ROW;
                if (k_col < d) {
                    partial += q_reg[c] * to_float(k_smem[k_col]);
                }
            }
            float dot = subwarp_reduce_sum<THREADS_PER_ROW>(partial);
            if (lane == 0) {
                S_tile[row * s_stride + j] = dot * scale;
            }
        }
        __syncwarp();

        // 2. Online softmax statistics update for this row
        float m_local = -INFINITY;
        for (int j = lane; j < tile_kv_len; j += THREADS_PER_ROW) {
            m_local = fmaxf(m_local, S_tile[row * s_stride + j]);
        }
        float m_block = subwarp_reduce_max<THREADS_PER_ROW>(m_local);
        float m_new = fmaxf(m_prev, m_block);
        float alpha = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        float l_local = 0.0f;
        for (int j = lane; j < tile_kv_len; j += THREADS_PER_ROW) {
            float p = (m_new == -INFINITY) ? 0.0f : expf(S_tile[row * s_stride + j] - m_new);
            S_tile[row * s_stride + j] = p;
            l_local += p;
        }
        float l_block = subwarp_reduce_sum<THREADS_PER_ROW>(l_local);
        l_prev = alpha * l_prev + l_block;
        m_prev = m_new;
        __syncwarp();

        // 3. Rescale output accumulator and accumulate P_tile * V_tile
        #pragma unroll
        for (int c = 0; c < D_PER_THREAD; ++c) {
            o_reg[c] *= alpha;
        }
        for (int j = 0; j < tile_kv_len; ++j) {
            float p_val = S_tile[row * s_stride + j];
            const T* v_smem = V_tile + j * kv_stride;
            #pragma unroll
            for (int c = 0; c < D_PER_THREAD; ++c) {
                int k_col = lane + c * THREADS_PER_ROW;
                if (k_col < d) {
                    o_reg[c] += p_val * to_float(v_smem[k_col]);
                }
            }
        }
        __syncthreads();
    }

    if (q_row < N) {
        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        T* o_ptr = O + (static_cast<size_t>(bh) * N + q_row) * d;
        #pragma unroll
        for (int c = 0; c < D_PER_THREAD; ++c) {
            int k_col = lane + c * THREADS_PER_ROW;
            if (k_col < d) {
                o_ptr[k_col] = from_float<T>(o_reg[c] * inv_l);
            }
        }
    }
}

template <typename T, int Br, int Bc, int D_CAP>
static void launch_tiled_impl(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    int BH,
    int N,
    int d,
    cudaStream_t stream) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int PAD_KV = (sizeof(T) == 2) ? 2 : 1;
    constexpr int PAD_S = 1;

    int kv_stride = d + PAD_KV;
    int s_stride = Bc + PAD_S;

    size_t kv_bytes = static_cast<size_t>(2) * Bc * kv_stride * sizeof(T);
    size_t s_byte_offset = (kv_bytes + 3) & ~size_t(3);
    size_t smem_bytes = s_byte_offset + static_cast<size_t>(Br) * s_stride * sizeof(float);

    auto kernel = tiled_attention_kernel<T, Br, Bc, D_CAP, BLOCK_THREADS>;
    if (smem_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }

    float scale = 1.0f / sqrtf(static_cast<float>(d));
    dim3 grid(CEIL_DIV(N, Br), BH);
    dim3 block(BLOCK_THREADS);
    kernel<<<grid, block, smem_bytes, stream>>>(
        Q, K, V, O, N, d, scale, kv_stride, s_stride, s_byte_offset);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T, int Br, int Bc>
static void dispatch_dcap(
    const T* Q, const T* K, const T* V, T* O,
    int BH, int N, int d, cudaStream_t stream) {
    if (d <= 64) {
        launch_tiled_impl<T, Br, Bc, 64>(Q, K, V, O, BH, N, d, stream);
    } else if (d <= 128) {
        launch_tiled_impl<T, Br, Bc, 128>(Q, K, V, O, BH, N, d, stream);
    } else if (d <= 256) {
        launch_tiled_impl<T, Br, Bc, 256>(Q, K, V, O, BH, N, d, stream);
    } else {
        fprintf(stderr, "tiled_attention supports d <= 256, got %d\n", d);
        exit(EXIT_FAILURE);
    }
}

template <typename T>
void launch_tiled_attention(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    int B,
    int H,
    int N,
    int d,
    int Br,
    int Bc,
    cudaStream_t stream) {
    int BH = B * H;
    if (Br == 16 && Bc == 16) {
        dispatch_dcap<T, 16, 16>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 16 && Bc == 32) {
        dispatch_dcap<T, 16, 32>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 16 && Bc == 64) {
        dispatch_dcap<T, 16, 64>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 32 && Bc == 16) {
        dispatch_dcap<T, 32, 16>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 32 && Bc == 32) {
        dispatch_dcap<T, 32, 32>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 32 && Bc == 64) {
        dispatch_dcap<T, 32, 64>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 64 && Bc == 16) {
        dispatch_dcap<T, 64, 16>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 64 && Bc == 32) {
        dispatch_dcap<T, 64, 32>(Q, K, V, O, BH, N, d, stream);
    } else if (Br == 64 && Bc == 64) {
        dispatch_dcap<T, 64, 64>(Q, K, V, O, BH, N, d, stream);
    } else {
        fprintf(stderr, "Unsupported tile size (Br=%d, Bc=%d). Supported: {16, 32, 64}.\n", Br, Bc);
        exit(EXIT_FAILURE);
    }
}

template void launch_tiled_attention<float>(
    const float*, const float*, const float*, float*, int, int, int, int, int, int, cudaStream_t);

template void launch_tiled_attention<__half>(
    const __half*, const __half*, const __half*, __half*, int, int, int, int, int, int, cudaStream_t);
