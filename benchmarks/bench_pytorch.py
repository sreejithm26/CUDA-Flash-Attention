import csv
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.python.baseline import standard_attention, sdpa_attention


def benchmark_fn(fn, q, k, v, warmup=5, iters=20):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup):
        _ = fn(q, k, v)
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iters):
        _ = fn(q, k, v)
    end_event.record()
    torch.cuda.synchronize()

    latency_ms = start_event.elapsed_time(end_event) / iters
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return latency_ms, peak_mem_mb


def main():
    if not torch.cuda.is_available():
        print("CUDA not available!")
        sys.exit(1)

    device = torch.device("cuda")
    num_heads = 8
    batch_sizes = [1, 2, 4]
    seq_lens = [128, 512, 1024, 2048, 4096]
    head_dims = [32, 64, 128]
    dtypes = [("fp32", torch.float32), ("fp16", torch.float16)]

    os.makedirs("results", exist_ok=True)
    out_csv = "results/pytorch_baseline.csv"
    rows = []

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'dtype':<6} {'B':<3} {'H':<3} {'N':<5} {'d':<4} | {'Std ms':<10} {'Std MB':<10} | {'SDPA ms':<10} {'SDPA MB':<10}")
    print("-" * 80)

    for dtype_name, dtype in dtypes:
        for B in batch_sizes:
            for d in head_dims:
                for N in seq_lens:
                    q = torch.randn(B, num_heads, N, d, device=device, dtype=dtype)
                    k = torch.randn(B, num_heads, N, d, device=device, dtype=dtype)
                    v = torch.randn(B, num_heads, N, d, device=device, dtype=dtype)

                    try:
                        std_ms, std_mb = benchmark_fn(standard_attention, q, k, v)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        std_ms, std_mb = float("nan"), float("nan")

                    try:
                        sdpa_ms, sdpa_mb = benchmark_fn(sdpa_attention, q, k, v)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        sdpa_ms, sdpa_mb = float("nan"), float("nan")

                    std_ms_s = f"{std_ms:.3f}" if std_ms == std_ms else "OOM"
                    std_mb_s = f"{std_mb:.1f}" if std_mb == std_mb else "OOM"
                    sdpa_ms_s = f"{sdpa_ms:.3f}" if sdpa_ms == sdpa_ms else "OOM"
                    sdpa_mb_s = f"{sdpa_mb:.1f}" if sdpa_mb == sdpa_mb else "OOM"

                    print(f"{dtype_name:<6} {B:<3} {num_heads:<3} {N:<5} {d:<4} | {std_ms_s:<10} {std_mb_s:<10} | {sdpa_ms_s:<10} {sdpa_mb_s:<10}")
                    rows.append({
                        "dtype": dtype_name,
                        "B": B,
                        "H": num_heads,
                        "N": N,
                        "d": d,
                        "std_ms": std_ms,
                        "std_mem_mb": std_mb,
                        "sdpa_ms": sdpa_ms,
                        "sdpa_mem_mb": sdpa_mb,
                    })

                    del q, k, v
                    torch.cuda.empty_cache()

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved baseline results to {out_csv}")


if __name__ == "__main__":
    main()
