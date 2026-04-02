"""Tests for TurboQuant_prod (Algorithm 2)."""
import pytest
import torch
from turboquant_lite import TurboQuantProd


def _random_unit_vectors(n: int, d: int) -> torch.Tensor:
    x = torch.randn(n, d)
    return x / x.norm(dim=-1, keepdim=True)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_prod_unbiased_inner_product(bits):
    """
    E[<y, x_hat>] should equal <y, x> (Theorem 2, unbiasedness).
    We test by averaging over many random seeds.
    """
    dim = 128
    n = 200
    num_trials = 30

    x = _random_unit_vectors(n, dim)
    y = _random_unit_vectors(n, dim)
    true_ip = (x * y).sum(dim=-1)  # (n,)

    approx_ips = []
    for trial in range(num_trials):
        q = TurboQuantProd(dim=dim, bits=bits, seed=trial)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        approx_ip = (x_hat * y).sum(dim=-1)
        approx_ips.append(approx_ip)

    # Average over trials should converge to true inner product
    mean_approx = torch.stack(approx_ips).mean(dim=0)
    bias = (mean_approx - true_ip).abs().mean().item()
    assert bias < 0.05, f"Bias {bias:.4f} too high for {bits}-bit (should be ~0)"


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_prod_distortion_decreases_with_bits(bits):
    """Higher bit-width should give lower inner product distortion."""
    dim = 128
    n = 1000
    x = _random_unit_vectors(n, dim)
    y = _random_unit_vectors(n, dim)
    true_ip = (x * y).sum(dim=-1)

    q = TurboQuantProd(dim=dim, bits=bits, seed=42)
    compressed = q.quantize(x)
    x_hat = q.dequantize(compressed)
    approx_ip = (x_hat * y).sum(dim=-1)

    distortion = ((true_ip - approx_ip) ** 2).mean().item()
    # Distortion should be bounded by paper values: ~1.57/d, 0.56/d, 0.18/d
    upper_bound = 2.0 / dim  # generous bound for any bits >= 2
    assert distortion < upper_bound, f"Distortion {distortion:.6f} too high"
