import csv
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.python.cuda_ops import tiled_attention


def time_kernel(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    device = torch.device("cuda")
    tile_sizes = [16, 32, 64]
    configs = [
        (2, 8, 1024, 64, "fp32", torch.float32),
        (2, 8, 1024, 128, "fp32", torch.float32),
        (2, 8, 1024, 64, "fp16", torch.float16),
        (2, 8, 1024, 128, "fp16", torch.float16),
    ]

    os.makedirs("results", exist_ok=True)
    rows = []

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'dtype':<6} {'B':<3} {'H':<3} {'N':<5} {'d':<4} {'Br':<4} {'Bc':<4} | {'Kernel ms':<10} {'Eff BW (GB/s)':<14}")
    print("-" * 72)

    for B, H, N, d, dtype_name, dtype in configs:
        q = torch.randn(B, H, N, d, device=device, dtype=dtype)
        k = torch.randn(B, H, N, d, device=device, dtype=dtype)
        v = torch.randn(B, H, N, d, device=device, dtype=dtype)
        elem_bytes = 4 if dtype == torch.float32 else 2
        min_io_bytes = 4 * B * H * N * d * elem_bytes

        for Br in tile_sizes:
            for Bc in tile_sizes:
                try:
                    ms = time_kernel(lambda: tiled_attention(q, k, v, Br=Br, Bc=Bc))
                    bw_gbs = (min_io_bytes / (ms * 1e-3)) / 1e9
                    print(f"{dtype_name:<6} {B:<3} {H:<3} {N:<5} {d:<4} {Br:<4} {Bc:<4} | {ms:<10.3f} {bw_gbs:<14.2f}")
                    rows.append({
                        "dtype": dtype_name,
                        "B": B,
                        "H": H,
                        "N": N,
                        "d": d,
                        "Br": Br,
                        "Bc": Bc,
                        "kernel_ms": ms,
                        "eff_bw_gbs": bw_gbs,
                    })
                except Exception as exc:
                    print(f"{dtype_name:<6} {B:<3} {H:<3} {N:<5} {d:<4} {Br:<4} {Bc:<4} | FAILED ({exc})")

        del q, k, v
        torch.cuda.empty_cache()

    out_csv = "results/tile_sweep.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved tile sweep results to {out_csv}")


if __name__ == "__main__":
    main()
