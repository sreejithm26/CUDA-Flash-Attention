# Technical Design Document: FlashAttention-Style Tiled Attention

## 1. Problem Statement & Memory Bottleneck

Standard scaled dot-product attention for batch size $B$, number of heads $H$, sequence length $N$, and head dimension $d$ is defined as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V$$

where $Q, K, V \in \mathbb{R}^{B \times H \times N \times d}$.

### Standard Attention Memory Complexity
A naive implementation materializes the intermediate attention score and probability matrices:
1. Compute $S = Q K^T / \sqrt{d} \in \mathbb{R}^{B \times H \times N \times N}$ and write it to HBM (global memory).
2. Read $S$ from HBM, compute $P = \text{softmax}(S) \in \mathbb{R}^{B \times H \times N \times N}$ row-wise, and write $P$ to HBM.
3. Read $P$ and $V$ from HBM, compute $O = P V \in \mathbb{R}^{B \times H \times N \times d}$, and write $O$ to HBM.

This incurs:
- **$O(B \cdot H \cdot N^2)$ memory footprint**, which quickly exceeds GPU HBM capacity for long sequences (e.g., $N = 4096$, $B=4, H=8$ in FP32 requires $>2\text{ GB}$ just for $S$ and $P$).
- **Memory-bandwidth bottleneck**: HBM bandwidth is orders of magnitude slower than SRAM (shared memory) and register bandwidth, so repeatedly reading/writing $N \times N$ matrices dominates runtime.

## 2. GPU Memory Hierarchy

| Memory Level | Scope | Latency | Capacity (RTX 3050, Ampere SM 8.6) |
| :--- | :--- | :--- | :--- |
| **Registers** | Per-thread | ~1 cycle | 256 KB per SM |
| **Shared Memory (SRAM)** | Per-threadblock | ~20-30 cycles | Up to 100 KB per SM |
| **L1 / L2 Cache** | SM / Device | ~30-200 cycles | 128 KB L1/SM, L2 shared |
| **HBM (Global Memory)** | Device-wide | ~400-600 cycles | 4 GB GDDR6 |

The core idea of FlashAttention is to keep $Q$, $K$, $V$ tiles in fast on-chip SRAM/registers and **never materialize the $N \times N$ matrix in HBM**, reducing HBM traffic from $O(N^2)$ to $O(N^2 d / M)$ (where $M$ is SRAM size) and peak extra memory from $O(N^2)$ to $O(N)$.

## 3. Tiling Strategy & Online Softmax

To compute $\text{softmax}(Q K^T / \sqrt{d}) V$ in a single pass over $K, V$ blocks without storing $S$ or $P$ in HBM:

1. **Partition $Q$** into row blocks of size $B_r$: $Q_1, \dots, Q_{T_r}$ where $T_r = \lceil N / B_r \rceil$.
2. **Partition $K, V$** into row blocks of size $B_c$: $K_1, \dots, K_{T_c}$ and $V_1, \dots, V_{T_c}$ where $T_c = \lceil N / B_c \rceil$.
3. For each query block $Q_i$, maintain per-row running statistics in registers/SRAM:
   - Running maximum: $m_i$ (initialized to $-\infty$)
   - Running normalization sum: $l_i$ (initialized to $0$)
   - Running output accumulator: $O_i$ (initialized to $0$)
4. Iterate over $K_j, V_j$ blocks ($j = 1 \dots T_c$):
   - Compute local score tile: $S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}} \in \mathbb{R}^{B_r \times B_c}$
   - Compute block row-max: $\tilde{m}_{ij} = \text{rowmax}(S_{ij})$
   - Update running max: $m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij})$
   - Compute unnormalized probabilities: $\tilde{P}_{ij} = \exp(S_{ij} - m_i^{\text{new}})$
   - Rescale previous sum and update:
     $$l_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} l_i + \text{rowsum}(\tilde{P}_{ij})$$
   - Rescale previous output and accumulate:
     $$O_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} O_i + \tilde{P}_{ij} V_j$$
   - Commit $m_i \leftarrow m_i^{\text{new}}$, $l_i \leftarrow l_i^{\text{new}}$, $O_i \leftarrow O_i^{\text{new}}$.
5. After all $K_j, V_j$ blocks are processed, normalize once:
   $$O_i^{\text{final}} = \frac{O_i}{l_i}$$

### Why This Works
Because $\exp(x - m^{\text{new}}) = \exp(m - m^{\text{new}}) \cdot \exp(x - m)$, multiplying the previous $l_i$ and $O_i$ by $e^{m_i - m_i^{\text{new}}}$ retroactively shifts all prior exponentials to the new maximum $m_i^{\text{new}}$ without ever needing to re-read previous $S_{ij}$ values.

## 4. Proposed Kernel Architecture

We will build and benchmark four progressive implementations:
1. **PyTorch Baseline (`src/python/baseline.py`)**: Standard `QK^T -> scale -> softmax -> PV` and `torch.nn.functional.scaled_dot_product_attention` (SDPA).
2. **Naive Multi-Kernel CUDA (`src/cuda/naive_attention.cu`)**: Separate kernels for `QK^T + scale`, `row-wise softmax`, and `P * V`, materializing $S$ and $P$ in HBM.
3. **Fused Single-Kernel CUDA (`src/cuda/fused_attention.cu`)**: Single kernel per `(batch, head, query_row)` that computes $Q K^T / \sqrt{d}$, performs online/streaming softmax, and accumulates $P V$ without writing $S$ or $P$ to HBM.
4. **Tiled Online-Softmax CUDA (`src/cuda/tiled_attention.cu`)**: Shared-memory tiled FlashAttention-style kernel with configurable $(B_r, B_c)$ tile sizes, coalesced global-to-shared loads, and FP32/FP16 support.
