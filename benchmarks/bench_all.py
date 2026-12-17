import csv
import os
import sys
import time
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.python.baseline import standard_attention, sdpa_attention
from src.python.cuda_ops import (
    naive_attention,
    naive_attention_profiled,
    fused_attention,
    tiled_attention,
)


def measure_impl(fn, q, k, v, warmup=5, iters=15):
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    # Single run for peak memory measurement
    out = fn(q, k, v)
    torch.cuda.synchronize()
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    extra_mem_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2))

    for _ in range(warmup):
        _ = fn(q, k, v)
    torch.cuda.synchronize()

    # Kernel-only timing via CUDA events
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    for _ in range(iters):
        _ = fn(q, k, v)
    end_evt.record()
    torch.cuda.synchronize()
    kernel_ms = start_evt.elapsed_time(end_evt) / iters

    # End-to-end host wall-clock timing
    e2e_iters = max(3, iters // 2)
    t0 = time.perf_counter()
    for _ in range(e2e_iters):
        _ = fn(q, k, v)
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    e2e_ms = ((t1 - t0) * 1000.0) / e2e_iters

    return out, kernel_ms, e2e_ms, peak_mem_mb, extra_mem_mb


def main():
    device = torch.device("cuda")
    B, H, d = 2, 8, 64
    seq_lens = [128, 512, 1024, 2048, 4096]
    dtypes = [("fp32", torch.float32), ("fp16", torch.float16)]

    os.makedirs("results", exist_ok=True)
    rows = []
    naive_breakdown_rows = []

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'dtype':<5} {'N':<5} {'Impl':<16} | {'Kernel ms':<10} {'E2E ms':<10} {'Peak MB':<9} {'Extra MB':<9} {'Eff GB/s':<9} {'MaxAbs':<10}")
    print("-" * 96)

    for dtype_name, dtype in dtypes:
        elem_bytes = 4 if dtype == torch.float32 else 2
        for N in seq_lens:
            q = torch.randn(B, H, N, d, device=device, dtype=dtype)
            k = torch.randn(B, H, N, d, device=device, dtype=dtype)
            v = torch.randn(B, H, N, d, device=device, dtype=dtype)

            # FP32 ground truth for numerical error checking
            with torch.no_grad():
                ref = sdpa_attention(q.float(), k.float(), v.float()).to(dtype)

            min_io_bytes = 4 * B * H * N * d * elem_bytes

            # Profile Phase 03 naive individual kernels where memory allows
            try:
                _, qk_ms, sm_ms, pv_ms, tot_ms = naive_attention_profiled(q, k, v)
                naive_breakdown_rows.append({
                    "dtype": dtype_name, "B": B, "H": H, "N": N, "d": d,
                    "qk_scale_ms": qk_ms, "softmax_ms": sm_ms, "pv_ms": pv_ms, "total_ms": tot_ms,
                })
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()

            impls = [
                ("PyTorch Naive", standard_attention),
                ("Naive CUDA", naive_attention),
                ("Fused CUDA", fused_attention),
                ("Tiled CUDA 32x32", lambda a, b, c: tiled_attention(a, b, c, Br=32, Bc=32)),
                ("Tiled CUDA 64x32", lambda a, b, c: tiled_attention(a, b, c, Br=64, Bc=32)),
                ("PyTorch SDPA", sdpa_attention),
            ]

            warmup = 2 if N >= 2048 else 5
            iters = 6 if N >= 2048 else 15
            for name, fn in impls:
                try:
                    out, kernel_ms, e2e_ms, peak_mb, extra_mb = measure_impl(fn, q, k, v, warmup=warmup, iters=iters)
                    abs_err = (out.float() - ref.float()).abs()
                    max_abs = abs_err.max().item()
                    max_rel = (abs_err / (ref.float().abs() + 1e-6)).max().item()
                    eff_bw = (min_io_bytes / (kernel_ms * 1e-3)) / 1e9

                    print(f"{dtype_name:<5} {N:<5} {name:<16} | {kernel_ms:<10.3f} {e2e_ms:<10.3f} {peak_mb:<9.1f} {extra_mb:<9.1f} {eff_bw:<9.2f} {max_abs:<10.2e}", flush=True)
                    rows.append({
                        "dtype": dtype_name, "B": B, "H": H, "N": N, "d": d,
                        "impl": name,
                        "kernel_ms": kernel_ms,
                        "e2e_ms": e2e_ms,
                        "peak_mem_mb": peak_mb,
                        "extra_mem_mb": extra_mb,
                        "eff_bw_gbs": eff_bw,
                        "max_abs_err": max_abs,
                        "max_rel_err": max_rel,
                    })
                    del out
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"{dtype_name:<5} {N:<5} {name:<16} | {'OOM':<10} {'OOM':<10} {'OOM':<9} {'OOM':<9} {'OOM':<9} {'OOM':<10}")
                    rows.append({
                        "dtype": dtype_name, "B": B, "H": H, "N": N, "d": d,
                        "impl": name,
                        "kernel_ms": float("nan"), "e2e_ms": float("nan"),
                        "peak_mem_mb": float("nan"), "extra_mem_mb": float("nan"),
                        "eff_bw_gbs": float("nan"), "max_abs_err": float("nan"), "max_rel_err": float("nan"),
                    })

            del q, k, v, ref
            torch.cuda.empty_cache()

    with open("results/benchmark_all.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    if naive_breakdown_rows:
        with open("results/naive_kernel_breakdown.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=naive_breakdown_rows[0].keys())
            writer.writeheader()
            writer.writerows(naive_breakdown_rows)

    print("\nSaved results/benchmark_all.csv and results/naive_kernel_breakdown.csv")


if __name__ == "__main__":
    main()
