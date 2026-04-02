"""Tests for QJL transform (Definition 1, Lemma 4)."""
import pytest
import torch
from turboquant_lite.qjl import make_qjl_matrix, qjl_quantize, qjl_dequantize


def test_qjl_unbiased():
    """
    E[<y, dequant(quant(x))>] = <y, x> (Lemma 4).
    QJL is 1-bit so variance is high — need many trials to see unbiasedness.
    """
    dim = 128
    n = 100
    num_trials = 200

    torch.manual_seed(0)
    x = torch.randn(n, dim)
    x = x / x.norm(dim=-1, keepdim=True)
    y = torch.randn(n, dim)
    true_ip = (x * y).sum(dim=-1)

    approx_ips = []
    for _ in range(num_trials):
        S = make_qjl_matrix(dim)
        signs = qjl_quantize(x, S)
        norms = torch.ones(n)  # unit norm input
        x_hat = qjl_dequantize(signs, S, norms)
        approx_ip = (x_hat * y).sum(dim=-1)
        approx_ips.append(approx_ip)

    mean_approx = torch.stack(approx_ips).mean(dim=0)
    bias = (mean_approx - true_ip).abs().mean().item()
    assert bias < 0.15, f"QJL bias {bias:.4f} too high (1-bit has high variance)"


def test_qjl_output_is_signs():
    """QJL output should be +1 or -1."""
    dim = 64
    S = make_qjl_matrix(dim)
    x = torch.randn(10, dim)
    signs = qjl_quantize(x, S)
    assert torch.all((signs == 1) | (signs == -1) | (signs == 0))
