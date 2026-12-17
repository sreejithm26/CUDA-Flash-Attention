import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.python.baseline import standard_attention
from src.python.cuda_ops import naive_attention, fused_attention, tiled_attention


def compute_errors(out: torch.Tensor, ref: torch.Tensor):
    out_f = out.float()
    ref_f = ref.float()
    abs_err = (out_f - ref_f).abs()
    max_abs = abs_err.max().item()
    rel_err = abs_err / (ref_f.abs() + 1e-6)
    max_rel = rel_err.max().item()
    return max_abs, max_rel


def run_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return standard_attention(q.float(), k.float(), v.float()).to(q.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("d", [32, 64, 128, 40])
@pytest.mark.parametrize("N", [1, 7, 17, 64, 129, 512])
def test_all_kernels_correctness(dtype, d, N):
    torch.manual_seed(42)
    B, H = 2, 4
    q = torch.randn(B, H, N, d, device="cuda", dtype=dtype)
    k = torch.randn(B, H, N, d, device="cuda", dtype=dtype)
    v = torch.randn(B, H, N, d, device="cuda", dtype=dtype)

    ref = run_reference(q, k, v)
    atol = 1e-4 if dtype == torch.float32 else 3e-3
    rtol = 1e-3 if dtype == torch.float32 else 5e-3

    out_naive = naive_attention(q, k, v)
    max_abs, max_rel = compute_errors(out_naive, ref)
    assert max_abs < atol, f"Naive max_abs={max_abs:.2e} >= {atol} (N={N}, d={d}, {dtype})"
    assert torch.allclose(out_naive.float(), ref.float(), atol=atol, rtol=rtol)

    out_fused = fused_attention(q, k, v)
    max_abs, max_rel = compute_errors(out_fused, ref)
    assert max_abs < atol, f"Fused max_abs={max_abs:.2e} >= {atol} (N={N}, d={d}, {dtype})"
    assert torch.allclose(out_fused.float(), ref.float(), atol=atol, rtol=rtol)

    out_tiled = tiled_attention(q, k, v, Br=32, Bc=32)
    max_abs, max_rel = compute_errors(out_tiled, ref)
    assert max_abs < atol, f"Tiled max_abs={max_abs:.2e} >= {atol} (N={N}, d={d}, {dtype})"
    assert torch.allclose(out_tiled.float(), ref.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("Br,Bc", [(16, 16), (16, 64), (32, 32), (64, 16), (64, 64)])
@pytest.mark.parametrize("N", [15, 33, 65, 127, 255])
def test_tiled_non_multiple_tile_dims(Br, Bc, N):
    torch.manual_seed(123)
    B, H, d = 2, 3, 64
    q = torch.randn(B, H, N, d, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, N, d, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, N, d, device="cuda", dtype=torch.float32)

    ref = run_reference(q, k, v)
    out = tiled_attention(q, k, v, Br=Br, Bc=Bc)
    max_abs, max_rel = compute_errors(out, ref)
    assert max_abs < 1e-4, f"Tiled ({Br}x{Bc}) N={N} max_abs={max_abs:.2e}, max_rel={max_rel:.2e}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_long_sequence_tiled_and_fused(dtype):
    torch.manual_seed(7)
    B, H, N, d = 1, 4, 2048, 64
    q = torch.randn(B, H, N, d, device="cuda", dtype=dtype)
    k = torch.randn(B, H, N, d, device="cuda", dtype=dtype)
    v = torch.randn(B, H, N, d, device="cuda", dtype=dtype)

    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(dtype)
    atol = 1e-4 if dtype == torch.float32 else 3e-3

    out_fused = fused_attention(q, k, v)
    max_abs_f, _ = compute_errors(out_fused, ref)
    assert max_abs_f < atol

    out_tiled = tiled_attention(q, k, v, Br=32, Bc=32)
    max_abs_t, _ = compute_errors(out_tiled, ref)
    assert max_abs_t < atol


@pytest.mark.parametrize("scale_factor", [10.0, 25.0])
def test_numerical_stability_large_scores(scale_factor):
    torch.manual_seed(99)
    B, H, N, d = 2, 4, 257, 64
    q = torch.randn(B, H, N, d, device="cuda", dtype=torch.float32) * scale_factor
    k = torch.randn(B, H, N, d, device="cuda", dtype=torch.float32) * scale_factor
    v = torch.randn(B, H, N, d, device="cuda", dtype=torch.float32)

    ref = run_reference(q, k, v)

    for name, out in [
        ("naive", naive_attention(q, k, v)),
        ("fused", fused_attention(q, k, v)),
        ("tiled_16x16", tiled_attention(q, k, v, Br=16, Bc=16)),
        ("tiled_64x64", tiled_attention(q, k, v, Br=64, Bc=64)),
    ]:
        assert not torch.isnan(out).any(), f"{name} produced NaNs for scale_factor={scale_factor}"
        assert not torch.isinf(out).any(), f"{name} produced Infs for scale_factor={scale_factor}"
        max_abs, max_rel = compute_errors(out, ref)
        assert max_abs < 1e-3, f"{name} large-score max_abs={max_abs:.2e}, max_rel={max_rel:.2e}"
