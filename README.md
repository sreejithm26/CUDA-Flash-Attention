# FlashAttention-Style Tiled Attention Kernel

How much GPU memory can we save by computing attention a tile at a time? This project implements the forward pass of dense, unmasked scaled dot-product attention in CUDA, with FP16 and FP32 inputs and PyTorch bindings.

## Benchmark results

At **4,096 tokens**, the 64×32 tiled kernel cut extra peak allocation from **2,056 MiB to 8 MiB** and ran **4.13× faster** than naive CUDA. PyTorch's built-in scaled dot-product attention (SDPA) was **12.78× faster** than the tiled kernel in the same run.

![FP16 results from 128 to 4,096 tokens. Naive CUDA allocation grows roughly quadratically while tiled allocation grows linearly. Tiled CUDA beats naive CUDA in latency at all five lengths.](docs/attention-scaling.png)

The table shows the longest sequence on an NVIDIA GeForce RTX 3050 Laptop GPU (Ampere, `sm_86`), with FP16 inputs, batch size 2, 8 heads and head dimension 64.

| Implementation | CUDA event time (ms) | End-to-end (ms) | Extra peak (MiB) |
| --- | ---: | ---: | ---: |
| PyTorch naive | 47.25 | 49.01 | 1,032 |
| Naive CUDA | 558.18 | 587.86 | 2,056 |
| Fused CUDA | 1,511.43 | 1,511.86 | 8 |
| Tiled CUDA 32×32 | 169.96 | 160.32 | 8 |
| **Tiled CUDA 64×32** | **135.03** | **135.87** | **8** |
| PyTorch SDPA | 10.56 | 13.19 | 8 |

**Where did the 2,048 MiB go?** Naive CUDA stores both scores and probabilities in FP32. Each needs `2 × 8 × 4096² × 4 bytes = 1,024 MiB`. Online softmax lets the fused and tiled kernels discard scores as they go. The remaining 8 MiB is the FP16 output. Doubling the sequence from 2,048 to 4,096 tokens doubles tiled output storage while quadrupling the number of query–key pairs.

**Why tile after fusion?** The fused kernel processes one query row per block. The tiled kernel shares a block of keys and values across query rows. At this shape, 64×32 tiling ran **11.19× faster** than fusion alone with the same extra allocation. Its maximum absolute error was **6.10 × 10⁻⁵** against FP32 SDPA rounded to FP16.

[Full FP16 and FP32 results (CSV)](docs/benchmark_all.csv) · [Measurement code](benchmarks/bench_all.py) · [Correctness tests](tests/test_correctness.py)

The chart and table summarize one saved run. At 4,096 tokens the benchmark uses two warm-ups, six CUDA-event iterations and three separately timed, synchronized wall-clock iterations. Extra peak is the increase in PyTorch-allocated memory during one call, including its output, rounded here to the nearest MiB. The script leaves SDPA backend selection to PyTorch. Run steps 5–6 below to generate fresh results under `results/`.

## Implementation roadmap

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
# On a fresh checkout, create the environment first with uv venv .venv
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
