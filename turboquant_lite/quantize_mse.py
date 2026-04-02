"""
Algorithm 1: TurboQuant_mse — MSE-optimal vector quantization.

Paper reference: Section 3.1, Algorithm 1, Theorem 1.

Pipeline:
    1. Store ||x|| and normalize to unit sphere
    2. Rotate: y = Pi @ x  (each coord -> Beta dist ~ N(0, 1/d))
    3. Scalar quantize each coordinate with Lloyd-Max codebook
    4. Dequantize: look up centroids, rotate back, rescale by ||x||

Distortion bound (Theorem 1):
    D_mse <= sqrt(3)*pi/2 * 1/4^b  for any b >= 0
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .codebook import get_codebook, scalar_dequantize, scalar_quantize
from .rotation import make_rotation, rotate, rotate_back


@dataclass
class MSECompressed:
    """Compressed representation from TurboQuant_mse."""
    indices: Tensor    # (n, d) int — codebook indices, b bits each
    norms: Tensor      # (n,) float — original L2 norms
    bits: int          # bit-width used


class TurboQuantMSE:
    """
    MSE-optimal vector quantizer (Algorithm 1).

    Args:
        dim: Vector dimension d.
        bits: Bit-width per coordinate (1-4).
        rotation_mode: "hadamard" (requires power-of-2 dim) or "dense".
        device: Target device.
        seed: Optional RNG seed for reproducible rotation matrix.
    """

    def __init__(
        self,
        dim: int,
        bits: int = 2,
        rotation_mode: str = "dense",
        device: torch.device | None = None,
        seed: int | None = None,
    ):
        if bits < 1 or bits > 4:
            raise ValueError(f"bits must be 1-4, got {bits}")

        self.dim = dim
        self.bits = bits
        self.device = device

        # Generate rotation matrix Pi (Algorithm 1, line 2)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)

        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            self.Pi = make_rotation(dim, mode=rotation_mode, device=device)

        # Precompute codebook (Algorithm 1, line 3)
        self.centroids, self.boundaries = get_codebook(bits, dim)
        if device is not None:
            self.centroids = self.centroids.to(device)
            self.boundaries = self.boundaries.to(device)

    def quantize(self, x: Tensor) -> MSECompressed:
        """
        Quant_mse(x): Algorithm 1, lines 4-7.

        Args:
            x: (n, d) input vectors.

        Returns:
            MSECompressed with indices and norms.
        """
        # Store norms and normalize
        norms = x.norm(dim=-1)  # (n,)
        x_unit = x / norms.unsqueeze(-1).clamp(min=1e-12)

        # Step 1: Rotate (line 5)
        y = rotate(x_unit, self.Pi)  # (n, d)

        # Step 2: Scalar quantize each coordinate (line 6)
        indices = scalar_quantize(y, self.boundaries)  # (n, d)

        return MSECompressed(indices=indices, norms=norms, bits=self.bits)

    def dequantize(self, compressed: MSECompressed) -> Tensor:
        """
        DeQuant_mse(idx): Algorithm 1, lines 8-11.

        Args:
            compressed: MSECompressed from quantize().

        Returns:
            x_hat: (n, d) reconstructed vectors.
        """
        # Step 1: Look up centroids (line 9)
        y_hat = scalar_dequantize(compressed.indices, self.centroids)  # (n, d)

        # Step 2: Rotate back (line 10)
        x_hat = rotate_back(y_hat, self.Pi)  # (n, d)

        # Rescale by original norms
        return x_hat * compressed.norms.unsqueeze(-1)

    def compute_residual(self, x: Tensor, compressed: MSECompressed) -> Tensor:
        """Compute residual r = x - DeQuant(Quant(x)) for use in TurboQuant_prod."""
        return x - self.dequantize(compressed)
