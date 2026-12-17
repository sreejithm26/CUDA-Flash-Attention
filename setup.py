import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

cxx_flags = ["/O2", "/std:c++20"] if os.name == "nt" else ["-O3", "-std=c++20"]
nvcc_flags = ["-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86"]
if os.name == "nt":
    nvcc_flags.append("-allow-unsupported-compiler")

setup(
    name="flash_attn_cuda",
    version="0.1.0",
    description="FlashAttention-Style Tiled Attention CUDA Kernels",
    ext_modules=[
        CUDAExtension(
            name="_flash_attn_cuda",
            sources=[
                "src/cuda/torch_bindings.cpp",
                "src/cuda/naive_attention.cu",
                "src/cuda/fused_attention.cu",
                "src/cuda/tiled_attention.cu",
            ],
            include_dirs=[os.path.abspath("src/cuda")],
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
