"""
TurboQuant-Lite: Clean implementation of Google TurboQuant (ICLR 2026).

Near-optimal vector quantization for KV cache compression and vector search.
Paper: https://arxiv.org/abs/2504.19874
"""

__version__ = "0.1.0"

from .quantize_mse import TurboQuantMSE, MSECompressed
from .quantize_prod import TurboQuantProd, ProdCompressed
from .codebook import get_codebook, PAPER_MSE
from .rotation import make_rotation
from .qjl import make_qjl_matrix

__all__ = [
    "TurboQuantMSE",
    "TurboQuantProd",
    "MSECompressed",
    "ProdCompressed",
    "get_codebook",
    "make_rotation",
    "make_qjl_matrix",
    "PAPER_MSE",
]
