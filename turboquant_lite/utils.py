"""Utility functions for TurboQuant-Lite."""

from __future__ import annotations

import torch
from torch import Tensor


def normalize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize vectors to unit norm, return (x_unit, norms)."""
    norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return x / norms, norms.squeeze(-1)


def mse_distortion(x: Tensor, x_hat: Tensor) -> Tensor:
    """Compute per-vector MSE: ||x - x_hat||^2, averaged over batch."""
    return ((x - x_hat) ** 2).sum(dim=-1).mean()


def inner_product_error(x: Tensor, x_hat: Tensor, y: Tensor) -> Tensor:
    """
    Compute inner product distortion: E[|<y,x> - <y,x_hat>|^2].
    x, x_hat, y: (n, d) tensors.
    """
    true_ip = (y * x).sum(dim=-1)       # (n,)
    approx_ip = (y * x_hat).sum(dim=-1)  # (n,)
    return ((true_ip - approx_ip) ** 2).mean()


def compression_ratio(original_bits: int, quantized_bits: float) -> float:
    """Compute compression ratio: original / quantized."""
    return original_bits / quantized_bits
