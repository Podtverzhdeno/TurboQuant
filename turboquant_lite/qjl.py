"""
Quantized Johnson-Lindenstrauss (QJL) transform.

Paper reference: Section 2.2, Definition 1 and Lemma 4.

QJL is a 1-bit quantizer that provides *unbiased* inner product estimates:
    Q_qjl(x) = sign(S @ x)
    Q_qjl^-1(z) = sqrt(pi/2) / d * S^T @ z

Properties (Lemma 4):
    - Unbiased: E[<y, dequant(quant(x))>] = <y, x>
    - Variance:  Var(...) <= pi / (2d) * ||y||^2
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def make_qjl_matrix(dim: int, device: torch.device | None = None) -> Tensor:
    """
    Generate the random projection matrix S with i.i.d. N(0,1) entries.
    Shape: (dim, dim).
    """
    return torch.randn(dim, dim, device=device)


def qjl_quantize(x: Tensor, S: Tensor) -> Tensor:
    """
    QJL quantization: sign(S @ x).

    Args:
        x: (..., d) input vectors (should be residuals with small norm).
        S: (d, d) random Gaussian projection matrix.

    Returns:
        signs: (..., d) tensor of +1/-1 values (stored as float for matmul compat).
    """
    projected = x @ S.T  # (..., d)
    return torch.sign(projected)  # +1 or -1; 0 maps to 0 (negligible probability)


def qjl_dequantize(signs: Tensor, S: Tensor, residual_norms: Tensor) -> Tensor:
    """
    QJL dequantization: sqrt(pi/2) / d * gamma * S^T @ z

    Args:
        signs: (..., d) tensor of +1/-1 sign bits.
        S: (d, d) the same random matrix used for quantization.
        residual_norms: (...,) L2 norms of the original residual vectors.

    Returns:
        reconstructed: (..., d) dequantized residual vectors.
    """
    d = S.shape[0]
    scale = math.sqrt(math.pi / 2) / d  # sqrt(pi/2) / d
    raw = signs @ S  # (..., d) — multiply by S^T = S transposed
    # Scale by per-vector residual norm
    return scale * residual_norms.unsqueeze(-1) * raw
