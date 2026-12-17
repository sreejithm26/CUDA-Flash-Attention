import os
import torch

try:
    import _flash_attn_cuda as _C
except ImportError as exc:
    raise ImportError(
        "CUDA extension '_flash_attn_cuda' is not built. "
        "Run: .venv\\Scripts\\python.exe setup.py build_ext --inplace"
    ) from exc


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _C.naive_attention(q.contiguous(), k.contiguous(), v.contiguous())


def naive_attention_profiled(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    return _C.naive_attention_profiled(q.contiguous(), k.contiguous(), v.contiguous())


def fused_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _C.fused_attention(q.contiguous(), k.contiguous(), v.contiguous())


def tiled_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    Br: int = 32,
    Bc: int = 32,
) -> torch.Tensor:
    return _C.tiled_attention(q.contiguous(), k.contiguous(), v.contiguous(), Br, Bc)
