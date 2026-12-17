import csv
import math
import os
from collections import defaultdict
import matplotlib.pyplot as plt


def load_csv(path):
    with open(path, "r") as f:
        return list(csv.DictReader(f))


def plot_benchmark_all():
    rows = load_csv("results/benchmark_all.csv")
    os.makedirs("results", exist_ok=True)

    for dtype in ["fp32", "fp16"]:
        sub = [r for r in rows if r["dtype"] == dtype]
        if not sub:
            continue

        by_impl = defaultdict(list)
        for r in sub:
            by_impl[r["impl"]].append(r)

        # 1. Latency scaling
        plt.figure(figsize=(8, 5))
        for impl, items in by_impl.items():
            xs = [int(i["N"]) for i in items if not math.isnan(float(i["kernel_ms"]))]
            ys = [float(i["kernel_ms"]) for i in items if not math.isnan(float(i["kernel_ms"]))]
            if xs:
                plt.plot(xs, ys, marker="o", label=impl)
        plt.title(f"Attention Kernel Latency Scaling ({dtype.upper()}, B=2, H=8, d=64)")
        plt.xlabel("Sequence Length (N)")
        plt.ylabel("Kernel Latency (ms)")
        plt.yscale("log")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/latency_scaling_{dtype}.png", dpi=150)
        plt.close()

        # 2. Extra Peak Memory
        plt.figure(figsize=(8, 5))
        for impl, items in by_impl.items():
            xs = [int(i["N"]) for i in items if not math.isnan(float(i["extra_mem_mb"]))]
            ys = [float(i["extra_mem_mb"]) for i in items if not math.isnan(float(i["extra_mem_mb"]))]
            if xs:
                plt.plot(xs, ys, marker="s", label=impl)
        plt.title(f"Extra Workspace Memory Usage ({dtype.upper()}, B=2, H=8, d=64)")
        plt.xlabel("Sequence Length (N)")
        plt.ylabel("Extra Peak Memory (MB)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/peak_memory_{dtype}.png", dpi=150)
        plt.close()

        # 3. Effective Bandwidth
        plt.figure(figsize=(8, 5))
        for impl, items in by_impl.items():
            xs = [int(i["N"]) for i in items if not math.isnan(float(i["eff_bw_gbs"]))]
            ys = [float(i["eff_bw_gbs"]) for i in items if not math.isnan(float(i["eff_bw_gbs"]))]
            if xs:
                plt.plot(xs, ys, marker="^", label=impl)
        plt.title(f"Effective Algorithmic HBM Bandwidth ({dtype.upper()}, B=2, H=8, d=64)")
        plt.xlabel("Sequence Length (N)")
        plt.ylabel("Effective Bandwidth (GB/s)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/effective_bw_{dtype}.png", dpi=150)
        plt.close()


def plot_tile_sweep():
    path = "results/tile_sweep.csv"
    if not os.path.exists(path):
        return
    rows = load_csv(path)
    tiles = [16, 32, 64]

    for dtype in ["fp32", "fp16"]:
        for d in ["64", "128"]:
            sub = [r for r in rows if r["dtype"] == dtype and r["d"] == d]
            if not sub:
                continue
            grid = [[0.0 for _ in tiles] for _ in tiles]
            for r in sub:
                bi = tiles.index(int(r["Br"]))
                bj = tiles.index(int(r["Bc"]))
                grid[bi][bj] = float(r["kernel_ms"])

            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(grid, cmap="viridis_r")
            ax.set_xticks(range(len(tiles)), labels=[str(t) for t in tiles])
            ax.set_yticks(range(len(tiles)), labels=[str(t) for t in tiles])
            ax.set_xlabel("Bc (Key/Value Tile Size)")
            ax.set_ylabel("Br (Query Tile Size)")
            ax.set_title(f"Tiled Kernel Latency ms ({dtype.upper()}, N=1024, d={d})")
            for i in range(len(tiles)):
                for j in range(len(tiles)):
                    ax.text(j, i, f"{grid[i][j]:.2f}", ha="center", va="center", color="white")
            fig.colorbar(im, ax=ax)
            plt.tight_layout()
            plt.savefig(f"results/tile_heatmap_{dtype}_d{d}.png", dpi=150)
            plt.close()


def main():
    if os.path.exists("results/benchmark_all.csv"):
        plot_benchmark_all()
        print("Generated benchmark plots in results/")
    if os.path.exists("results/tile_sweep.csv"):
        plot_tile_sweep()
        print("Generated tile heatmap plots in results/")


if __name__ == "__main__":
    main()
