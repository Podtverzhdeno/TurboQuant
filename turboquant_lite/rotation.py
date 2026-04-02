"""
Random rotation for TurboQuant.

Paper reference: Section 3.1, Algorithm 1, line 2.
The rotation Pi maps any worst-case vector to a uniformly random point
on the unit hypersphere, making each coordinate follow a Beta distribution.

Two modes:
  - "hadamard": Randomized Hadamard transform, O(d log d). Requires d = power of 2.
  - "dense": Full random orthogonal matrix via QR decomposition, O(d^2).
"""

from __future__ import annotations

import torch
from torch import Tensor


def random_hadamard_matrix(dim: int, device: torch.device | None = None) -> Tensor:
    """
    Construct a randomized Hadamard matrix: D @ H / sqrt(d),
    where D is a random sign-flip diagonal and H is the Walsh-Hadamard matrix.

    Requires dim to be a power of 2.
    """
    if dim & (dim - 1) != 0:
        raise ValueError(f"Hadamard requires dim to be power of 2, got {dim}")

    # Build Walsh-Hadamard matrix recursively
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < dim:
        H = torch.cat([
            torch.cat([H, H], dim=1),
            torch.cat([H, -H], dim=1),
        ], dim=0)

    # Random sign flips (diagonal D)
    signs = torch.randint(0, 2, (dim,), device=device, dtype=torch.float32) * 2 - 1
    return (signs.unsqueeze(1) * H) / (dim ** 0.5)


def random_orthogonal_matrix(dim: int, device: torch.device | None = None) -> Tensor:
    """
    Generate a uniformly random orthogonal matrix via QR decomposition
    of a random Gaussian matrix. O(d^2) but works for any dimension.
    """
    G = torch.randn(dim, dim, device=device)
    Q, R = torch.linalg.qr(G)
    # Ensure uniform Haar measure: fix signs using diagonal of R
    diag_sign = torch.sign(torch.diag(R))
    diag_sign[diag_sign == 0] = 1.0
    return Q * diag_sign.unsqueeze(0)


def make_rotation(dim: int, mode: str = "hadamard", device: torch.device | None = None) -> Tensor:
    """
    Create a random rotation matrix Pi of shape (dim, dim).

    Args:
        dim: Vector dimension.
        mode: "hadamard" (fast, requires power-of-2 dim) or "dense" (any dim).
        device: Target device.

    Returns:
        Pi: (dim, dim) orthogonal matrix.
    """
    if mode == "hadamard":
        return random_hadamard_matrix(dim, device=device)
    elif mode == "dense":
        return random_orthogonal_matrix(dim, device=device)
    else:
        raise ValueError(f"Unknown rotation mode: {mode!r}. Use 'hadamard' or 'dense'.")


def rotate(x: Tensor, Pi: Tensor) -> Tensor:
    """Apply rotation: y = x @ Pi^T  (batch-friendly)."""
    return x @ Pi.T


def rotate_back(y: Tensor, Pi: Tensor) -> Tensor:
    """Inverse rotation: x = y @ Pi  (since Pi is orthogonal, Pi^-1 = Pi^T)."""
    return y @ Pi
