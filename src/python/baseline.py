import math
import torch
import torch.nn.functional as F


def standard_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Standard scaled dot-product attention in PyTorch.
    Args:
        q, k, v: Tensors of shape (B, H, N, d)
    Returns:
        Output tensor of shape (B, H, N, d)
    """
    d = q.size(-1)
    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def sdpa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    PyTorch built-in scaled_dot_product_attention (FlashAttention / MemEfficient / Math).
    """
    return F.scaled_dot_product_attention(q, k, v)
