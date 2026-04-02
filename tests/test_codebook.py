"""Tests for Lloyd-Max codebook."""
import pytest
import torch
from turboquant_lite.codebook import get_codebook, scalar_quantize, scalar_dequantize


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_codebook_shapes(bits):
    centroids, boundaries = get_codebook(bits, dim=128)
    assert centroids.shape == (2 ** bits,)
    assert boundaries.shape == (2 ** bits - 1,)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_centroids_sorted(bits):
    centroids, boundaries = get_codebook(bits, dim=128)
    assert torch.all(centroids[1:] >= centroids[:-1])
    assert torch.all(boundaries[1:] >= boundaries[:-1])


def test_scalar_quantize_roundtrip():
    centroids, boundaries = get_codebook(2, dim=128)
    # Quantize the centroids themselves — should map to their own indices
    indices = scalar_quantize(centroids, boundaries)
    reconstructed = scalar_dequantize(indices, centroids)
    assert torch.allclose(centroids, reconstructed)


def test_invalid_bits():
    with pytest.raises(ValueError):
        get_codebook(0, dim=128)
    with pytest.raises(ValueError):
        get_codebook(5, dim=128)
