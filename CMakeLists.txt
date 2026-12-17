cmake_minimum_required(VERSION 3.18)
project(FlashAttentionCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)

add_executable(flash_attn_standalone
    src/cuda/standalone_main.cu
    src/cuda/naive_attention.cu
    src/cuda/fused_attention.cu
    src/cuda/tiled_attention.cu
)

target_include_directories(flash_attn_standalone PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda)
target_compile_options(flash_attn_standalone PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
