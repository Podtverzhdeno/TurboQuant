"""
Algorithm 2: TurboQuant_prod — Unbiased inner-product optimal quantization.

Paper reference: Section 3.2, Algorithm 2, Theorem 2.

Two-stage approach:
    1. Apply TurboQuant_mse with (b-1) bits
    2. Compute residual r = x - DeQuant_mse(Quant_mse(x))
    3. Apply QJL (1-bit sign quantization) to the residual
    4. Store: (mse_indices, qjl_signs, residual_norm, original_norm)

This yields an *unbiased* inner product estimator:
    E[<y, x_hat>] = <y, x>

Distortion bound (Theorem 2):
    D_prod <= sqrt(3)*pi^2 * ||y||^2 / d * 1/4^b
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .qjl import make_qjl_matrix, qjl_dequantize, qjl_quantize
from .quantize_mse import MSECompressed, TurboQuantMSE


@dataclass
class ProdCompressed:
    """Compressed representation from TurboQuant_prod."""
    mse_compressed: MSECompressed  # (b-1)-bit MSE quantization
    qjl_signs: Tensor              # (n, d) sign bits from QJL on residual
    residual_norms: Tensor         # (n,) ||r||_2 of residual vectors
    norms: Tensor                  # (n,) original ||x||_2


class TurboQuantProd:
    """
    Inner-product optimal vector quantizer (Algorithm 2).

    Uses (bits-1) bits for MSE stage + 1 bit for QJL residual correction.
    Total: `bits` bits per coordinate.

    Args:
        dim: Vector dimension d.
        bits: Total bit-width per coordinate (2-4). Must be >= 2 (1 bit MSE + 1 bit QJL).
        rotation_mode: "hadamard" or "dense".
        device: Target device.
        seed: Optional RNG seed for reproducibility.
    """

    def __init__(
        self,
        dim: int,
        bits: int = 3,
        rotation_mode: str = "dense",
        device: torch.device | None = None,
        seed: int | None = None,
    ):
        if bits < 2 or bits > 4:
            raise ValueError(f"TurboQuantProd requires bits 2-4, got {bits}")

        self.dim = dim
        self.bits = bits
        self.device = device

        # Stage 1: MSE quantizer with (b-1) bits (Algorithm 2, line 2)
        self.mse_quantizer = TurboQuantMSE(
            dim=dim,
            bits=bits - 1,
            rotation_mode=rotation_mode,
            device=device,
            seed=seed,
        )

        # Stage 2: QJL random projection matrix S (Algorithm 2, line 3)
        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed + 1_000_000)  # different seed from rotation
            self.S = make_qjl_matrix(dim, device=device)

    def quantize(self, x: Tensor) -> ProdCompressed:
        """
        Quant_prod(x): Algorithm 2, lines 4-8.

        Args:
            x: (n, d) input vectors.

        Returns:
            ProdCompressed with MSE indices, QJL signs, and norms.
        """
        norms = x.norm(dim=-1)  # (n,)
        x_unit = x / norms.unsqueeze(-1).clamp(min=1e-12)

        # Stage 1: MSE quantize with (b-1) bits (line 5)
        mse_compressed = self.mse_quantizer.quantize(x_unit)

        # Compute residual r = x_unit - DeQuant_mse(idx) (line 6)
        residual = self.mse_quantizer.compute_residual(x_unit, mse_compressed)
        residual_norms = residual.norm(dim=-1)  # (n,)

        # Normalize residual for QJL (QJL expects unit-norm input)
        residual_unit = residual / residual_norms.unsqueeze(-1).clamp(min=1e-12)

        # Stage 2: QJL on residual (line 7)
        qjl_signs = qjl_quantize(residual_unit, self.S)  # (n, d)

        return ProdCompressed(
            mse_compressed=mse_compressed,
            qjl_signs=qjl_signs,
            residual_norms=residual_norms,
            norms=norms,
        )

    def dequantize(self, compressed: ProdCompressed) -> Tensor:
        """
        DeQuant_prod(idx, qjl, gamma): Algorithm 2, lines 9-12.

        Returns:
            x_hat: (n, d) reconstructed vectors with unbiased inner products.
        """
        # Stage 1: MSE reconstruction (line 10)
        x_mse = self.mse_quantizer.dequantize(compressed.mse_compressed)  # (n, d) unit-scale

        # Stage 2: QJL residual reconstruction (line 11)
        x_qjl = qjl_dequantize(
            compressed.qjl_signs,
            self.S,
            compressed.residual_norms,
        )  # (n, d)

        # Combine and rescale (line 12)
        x_hat = (x_mse + x_qjl) * compressed.norms.unsqueeze(-1)
        return x_hat
