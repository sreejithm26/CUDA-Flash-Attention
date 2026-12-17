#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct NaiveKernelTimings {
    float qk_scale_ms;
    float softmax_ms;
    float pv_ms;
    float total_ms;
};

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
    cudaStream_t stream = 0,
    NaiveKernelTimings* timings = nullptr);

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
    cudaStream_t stream = 0);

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
    cudaStream_t stream = 0);
