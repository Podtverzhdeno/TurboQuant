"""Tests for random rotation matrices."""
import pytest
import torch
from turboquant_lite.rotation import make_rotation, rotate, rotate_back


def test_dense_orthogonality():
    Pi = make_rotation(64, mode="dense")
    eye = Pi @ Pi.T
    assert torch.allclose(eye, torch.eye(64), atol=1e-5)


def test_hadamard_orthogonality():
    Pi = make_rotation(64, mode="hadamard")
    eye = Pi @ Pi.T
    assert torch.allclose(eye, torch.eye(64), atol=1e-5)


def test_rotate_preserves_norm():
    Pi = make_rotation(128, mode="dense")
    x = torch.randn(50, 128)
    y = rotate(x, Pi)
    x_norms = x.norm(dim=-1)
    y_norms = y.norm(dim=-1)
    assert torch.allclose(x_norms, y_norms, atol=1e-4)


def test_rotate_back_is_inverse():
    Pi = make_rotation(128, mode="dense")
    x = torch.randn(50, 128)
    y = rotate(x, Pi)
    x_back = rotate_back(y, Pi)
    assert torch.allclose(x, x_back, atol=1e-5)


def test_invalid_mode():
    with pytest.raises(ValueError):
        make_rotation(64, mode="invalid")
