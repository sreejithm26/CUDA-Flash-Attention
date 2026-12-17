# FlashAttention-Style Tiled Attention Kernel

Progressive CUDA implementation and performance analysis of Scaled Dot-Product Attention on NVIDIA Ampere (`sm_86`, RTX 3050 Laptop GPU):

1. **Phase 01 — Foundation**: [docs/design.md](docs/design.md)
2. **Phase 02 — PyTorch Baseline**: [src/python/baseline.py](src/python/baseline.py), [benchmarks/bench_pytorch.py](benchmarks/bench_pytorch.py)
3. **Phase 03 — Naive Multi-Kernel CUDA**: [src/cuda/naive_attention.cu](src/cuda/naive_attention.cu)
4. **Phase 04 — Fused Single-Kernel CUDA**: [src/cuda/fused_attention.cu](src/cuda/fused_attention.cu)
5. **Phase 05 & 06 — Tiled Online-Softmax CUDA**: [src/cuda/tiled_attention.cu](src/cuda/tiled_attention.cu), [benchmarks/bench_tiles.py](benchmarks/bench_tiles.py)
6. **Phase 07 — Automated Correctness Suite**: [tests/test_correctness.py](tests/test_correctness.py)
7. **Phase 08 — Full Benchmarking & Plotting**: [benchmarks/bench_all.py](benchmarks/bench_all.py), [benchmarks/plot_results.py](benchmarks/plot_results.py)

## Quickstart (Windows PowerShell)

Open **Developer PowerShell for VS** (so `cl.exe` is on `PATH` for `nvcc`), `cd` to the repo root, and run:

```powershell
# 1. Install dependencies into .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe numpy pytest matplotlib tabulate setuptools wheel ninja

# 2. Build the PyTorch CUDA extension
.venv\Scripts\python.exe setup.py build_ext --inplace

# 3. Run Phase 02 PyTorch baseline benchmarks
.venv\Scripts\python.exe benchmarks\bench_pytorch.py

# 4. Run Phase 07 correctness & numerical stability tests
.venv\Scripts\python.exe -m pytest tests\test_correctness.py -v

# 5. Run Phase 06 tile size sweep (Br, Bc in {16, 32, 64})
.venv\Scripts\python.exe benchmarks\bench_tiles.py

# 6. Run Phase 08 full benchmark comparison & generate plots
.venv\Scripts\python.exe benchmarks\bench_all.py
.venv\Scripts\python.exe benchmarks\plot_results.py
```

## Standalone CUDA Build & Profiling (Nsight Compute / Compute Sanitizer)

```powershell
nvcc -O3 -std=c++17 -arch=sm_86 -Isrc/cuda src/cuda/standalone_main.cu src/cuda/naive_attention.cu src/cuda/fused_attention.cu src/cuda/tiled_attention.cu -o build\flash_attn_standalone.exe

# Memory & race-condition check (Phase 07)
compute-sanitizer --tool memcheck build\flash_attn_standalone.exe --N 257 --d 64 --Br 32 --Bc 32
compute-sanitizer --tool racecheck build\flash_attn_standalone.exe --N 257 --d 64 --Br 32 --Bc 32 --mode tiled

# Nsight Compute kernel profiling (Phase 06)
ncu --set full --kernel-name tiled_attention_kernel -o results\ncu_tiled build\flash_attn_standalone.exe --B 2 --H 8 --N 1024 --d 64 --Br 32 --Bc 32 --mode tiled
```
