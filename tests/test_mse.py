"""Tests for TurboQuant_mse (Algorithm 1)."""
import pytest
import torch
from turboquant_lite import TurboQuantMSE, PAPER_MSE


def _random_unit_vectors(n: int, d: int) -> torch.Tensor:
    x = torch.randn(n, d)
    return x / x.norm(dim=-1, keepdim=True)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_mse_distortion_within_bounds(bits):
    """MSE should be close to paper theoretical values (Theorem 1)."""
    dim = 128
    n = 5000
    q = TurboQuantMSE(dim=dim, bits=bits, seed=42)
    x = _random_unit_vectors(n, dim)

    compressed = q.quantize(x)
    x_hat = q.dequantize(compressed)

    mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
    # Allow 2x tolerance over paper value (implementation vs theory)
    assert mse < PAPER_MSE[bits] * 2.5, f"MSE {mse:.4f} too high for {bits}-bit (paper: {PAPER_MSE[bits]})"


def test_mse_preserves_norms():
    """Reconstructed vectors should have approximately correct norms."""
    dim = 128
    q = TurboQuantMSE(dim=dim, bits=2, seed=42)
    x = torch.randn(100, dim) * 3.0  # non-unit norms

    compressed = q.quantize(x)
    x_hat = q.dequantize(compressed)

    orig_norms = x.norm(dim=-1)
    recon_norms = x_hat.norm(dim=-1)
    # Norms should be roughly preserved
    ratio = recon_norms / orig_norms.clamp(min=1e-6)
    assert ratio.mean().item() == pytest.approx(1.0, abs=0.15)


def test_mse_deterministic_with_seed():
    """Same seed should produce identical results."""
    dim = 64
    q1 = TurboQuantMSE(dim=dim, bits=2, seed=123)
    q2 = TurboQuantMSE(dim=dim, bits=2, seed=123)
    x = _random_unit_vectors(50, dim)

    c1 = q1.quantize(x)
    c2 = q2.quantize(x)
    assert torch.equal(c1.indices, c2.indices)
