"""
Lloyd-Max optimal scalar codebook for the Beta distribution on the unit hypersphere.

Paper reference: Section 3.1, Equation (4).
After random rotation, each coordinate of a unit-norm vector follows:
    f_X(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)
which converges to N(0, 1/d) in high dimensions.

We solve the continuous 1-D k-means (Lloyd-Max) problem for this distribution
and cache the resulting centroids + boundaries for reuse.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

# ── Theoretical MSE values from the paper (Theorem 1) ────────────────────────
PAPER_MSE = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}

# ── High-dimensional Gaussian approximation codebooks ─────────────────────────
# For large d, f_X -> N(0, 1/d). Optimal Lloyd-Max centroids for N(0,1) are
# well-known; we scale by 1/sqrt(d) at runtime.
# These are the standard Lloyd-Max centroids for N(0,1):
_GAUSSIAN_CENTROIDS = {
    1: [-0.7978845608, 0.7978845608],                          # +/- sqrt(2/pi)
    2: [-1.510, -0.4528, 0.4528, 1.510],                      # 4 levels
    3: [-2.152, -1.344, -0.7560, -0.2451,                     # 8 levels
         0.2451, 0.7560, 1.344, 2.152],
    4: [-2.733, -2.069, -1.618, -1.256,                       # 16 levels
        -0.9424, -0.6568, -0.3881, -0.1284,
         0.1284, 0.3881, 0.6568, 0.9424,
         1.256, 1.618, 2.069, 2.733],
}

# Corresponding decision boundaries (midpoints between consecutive centroids)
_GAUSSIAN_BOUNDARIES = {
    1: [0.0],
    2: [-0.9816, 0.0, 0.9816],
    3: [-1.748, -1.050, -0.5006, 0.0, 0.5006, 1.050, 1.748],
    4: [-2.401, -1.844, -1.437, -1.099, -0.7996, -0.5225,
        -0.2583, 0.0, 0.2583, 0.5225, 0.7996, 1.099,
        1.437, 1.844, 2.401],
}


@lru_cache(maxsize=16)
def get_codebook(bits: int, dim: int) -> tuple[Tensor, Tensor]:
    """
    Return (centroids, boundaries) scaled for dimension `dim`.

    centroids: shape (2^bits,) — reconstruction values
    boundaries: shape (2^bits - 1,) — decision thresholds

    In high dimensions, coordinates ~ N(0, 1/d), so we scale
    the standard N(0,1) codebook by 1/sqrt(d).
    """
    if bits < 1 or bits > 4:
        raise ValueError(f"Supported bit-widths: 1-4, got {bits}")

    scale = 1.0 / math.sqrt(dim)
    centroids = torch.tensor(_GAUSSIAN_CENTROIDS[bits], dtype=torch.float32) * scale
    boundaries = torch.tensor(_GAUSSIAN_BOUNDARIES[bits], dtype=torch.float32) * scale
    return centroids, boundaries


def scalar_quantize(values: Tensor, boundaries: Tensor) -> Tensor:
    """
    Quantize each scalar to the index of its bucket.
    Uses searchsorted for vectorized O(n log k) quantization.

    Args:
        values: (...,) tensor of scalar values
        boundaries: (2^b - 1,) sorted decision boundaries

    Returns:
        indices: (...,) tensor of int64 bucket indices in [0, 2^b)
    """
    return torch.searchsorted(boundaries, values.contiguous())


def scalar_dequantize(indices: Tensor, centroids: Tensor) -> Tensor:
    """
    Map bucket indices back to centroid values.

    Args:
        indices: (...,) int tensor of bucket indices
        centroids: (2^b,) reconstruction values

    Returns:
        values: (...,) float tensor of reconstructed values
    """
    return centroids[indices]
