<div align="center">

# ⚡ TurboQuant-Lite

**Clean, minimal open-source implementation of Google's TurboQuant**
*Near-optimal vector quantization — ICLR 2026*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen.svg)](#tests)
[![Paper](https://img.shields.io/badge/arXiv-2504.19874-b31b1b.svg)](https://arxiv.org/abs/2504.19874)

[Paper](https://arxiv.org/abs/2504.19874) •
[Quick Start](#-quick-start) •
[How It Works](#-how-it-works) •
[Results](#-results) •
[API](#-api-reference)

</div>

---

## 🎯 What is this?

**TurboQuant-Lite** is a PyTorch implementation of the [TurboQuant](https://arxiv.org/abs/2504.19874) algorithm from Google Research (ICLR 2026). It compresses high-dimensional float vectors to **1–4 bits per coordinate** with mathematically proven near-optimal distortion.

### Use cases

| Use Case | What it does |
|----------|-------------|
| 🧠 **LLM KV-cache compression** | Shrink key/value vectors in transformer attention layers → fit longer contexts in less VRAM |
| 🔍 **Vector search** | Compress embeddings in vector databases → faster similarity search with less memory |
| 📦 **General vector compression** | Any scenario where you need to store/transmit float vectors compactly |

### Key properties

- **Near-optimal**: within 2.7× of the information-theoretic lower bound (Shannon)
- **Data-oblivious**: no training, no calibration, works on any vectors instantly
- **Unbiased inner products**: Algorithm 2 guarantees `E[<y, x̂>] = <y, x>` — critical for attention
- **Pure PyTorch**: ~400 lines of core code, no custom CUDA kernels

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/turboquant-lite.git
cd turboquant-lite

# Setup
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# Install
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .

# Run
python examples/demo.py
```

---

## 🔬 How It Works

TurboQuant is a **two-stage vector quantizer**. The core insight: after a random rotation, each coordinate of a unit vector follows a **Beta distribution** that is nearly independent of other coordinates. This means simple scalar quantization per coordinate is near-optimal.

### Algorithm 1 — `TurboQuantMSE` (MSE-optimal)

```
Input x (d floats, e.g. d=128)
    │
    ├─ Save ‖x‖, normalize to unit sphere
    │
    ▼
┌──────────────────────────┐
│  Random Rotation  Π · x  │  Each coordinate → Beta dist ≈ N(0, 1/d)
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Scalar Lloyd-Max Quant  │  Each coordinate independently
│  b bits per coordinate   │  Precomputed codebook for Beta dist
└────────────┬─────────────┘
             │
             ▼
    Output: index array (b bits × d) + 1 float norm
    Compression: 32/b × (e.g. 16× at 2-bit)
```

**Decode**: indices → centroids → inverse rotation `Πᵀ` → rescale by `‖x‖`

### Algorithm 2 — `TurboQuantProd` (unbiased inner products)

MSE-optimal quantizers introduce **bias** in inner product estimation. Algorithm 2 fixes this:

```
Stage 1:  TurboQuant_mse with (b−1) bits
Stage 2:  Residual r = x − DeQuant(Quant(x))
          QJL: sign(S · r)  →  1 bit per coordinate
          ─────────────────────────────────────────
          Total: b bits per coordinate, UNBIASED ✓
```

**QJL** (Quantized Johnson-Lindenstrauss) is a 1-bit transform that preserves inner products in expectation. Combined with the MSE stage that minimizes residual norm, this gives both low distortion and zero bias.

---

## 📊 Results

Output from `python examples/demo.py` (5000 vectors, d=128):

### Algorithm 1 — MSE Distortion

| Bits | Our MSE | Paper MSE | Match | Compression |
|:----:|--------:|----------:|:-----:|:-----------:|
| 1 | 0.3606 | 0.360 | ✅ 1.00× | 32× |
| 2 | 0.1160 | 0.117 | ✅ 0.99× | 16× |
| 3 | 0.0340 | 0.030 | ✅ 1.13× | 10.7× |
| 4 | 0.0094 | 0.009 | ✅ 1.04× | 8× |

### Algorithm 2 — Inner Product (unbiasedness)

| Bits | IP Error | Bias | Compression |
|:----:|:--------:|:----:|:-----------:|
| 2 | 0.0044 | +0.0002 | 16× |
| 3 | 0.0015 | −0.0001 | 10.7× |
| 4 | 0.0004 | −0.0006 | 8× |

> Bias ≈ 0 confirms Theorem 2 from the paper: inner products are **unbiased**.

### Information-theoretic context

| Bits | Our MSE | Lower Bound (Shannon) | Gap |
|:----:|--------:|---------------------:|:---:|
| 1 | 0.361 | 0.250 | 1.44× |
| 2 | 0.116 | 0.0625 | 1.86× |
| 3 | 0.034 | 0.0156 | 2.18× |
| 4 | 0.009 | 0.0039 | 2.40× |

Paper proves the gap is at most **2.7×** — our implementation confirms this.

---

## 📖 API Reference

### `TurboQuantMSE` — Algorithm 1

```python
from turboquant_lite import TurboQuantMSE

q = TurboQuantMSE(
    dim=128,              # vector dimension
    bits=2,               # 1-4 bits per coordinate
    rotation_mode="dense", # "dense" (any dim) or "hadamard" (power-of-2)
    seed=42,              # reproducible rotation matrix
)

# Quantize
compressed = q.quantize(x)          # x: (n, d) tensor
reconstructed = q.dequantize(compressed)  # (n, d) tensor

# compressed.indices — (n, d) int tensor, b bits each
# compressed.norms   — (n,) original vector norms
```

### `TurboQuantProd` — Algorithm 2

```python
from turboquant_lite import TurboQuantProd

q = TurboQuantProd(
    dim=128,
    bits=3,    # 2-4 (uses b-1 for MSE + 1 for QJL)
    seed=42,
)

compressed = q.quantize(x)
reconstructed = q.dequantize(compressed)

# Unbiased: E[<y, reconstructed>] = <y, x>
```

### Utilities

```python
from turboquant_lite.utils import mse_distortion, inner_product_error

mse = mse_distortion(x, x_hat)              # scalar
ip_err = inner_product_error(x, x_hat, y)    # scalar
```

---

## 📁 Project Structure

```
turboquant-lite/
├── turboquant_lite/
│   ├── __init__.py          # Public API exports
│   ├── codebook.py          # Lloyd-Max codebooks for Beta distribution
│   ├── rotation.py          # Random rotation: Hadamard + QR
│   ├── qjl.py               # Quantized Johnson-Lindenstrauss (1-bit)
│   ├── quantize_mse.py      # Algorithm 1: TurboQuant_mse
│   ├── quantize_prod.py     # Algorithm 2: TurboQuant_prod
│   └── utils.py             # MSE/IP metrics, helpers
├── tests/                   # 29 tests
│   ├── test_codebook.py     # Codebook shapes, sorting, roundtrip
│   ├── test_rotation.py     # Orthogonality, norm preservation, inverse
│   ├── test_qjl.py          # Unbiasedness, sign output
│   ├── test_mse.py          # MSE bounds, norm preservation, determinism
│   └── test_prod.py         # Unbiased IP, distortion scaling
├── examples/
│   └── demo.py              # Full demo with tables
├── benchmarks/
│   └── distortion.py        # MSE/IP across dimensions
├── pyproject.toml
└── LICENSE                  # MIT
```

---

## 🧪 Tests

```bash
pytest tests/ -v
```

```
tests/test_codebook.py    10 passed   — codebook shapes, sorting, roundtrip, validation
tests/test_mse.py          6 passed   — MSE bounds for 1-4 bits, norm preservation, determinism
tests/test_prod.py         6 passed   — unbiased inner products, distortion scaling
tests/test_qjl.py          2 passed   — QJL unbiasedness, sign output
tests/test_rotation.py     5 passed   — orthogonality, norm preservation, inverse
─────────────────────────────────────
                          29 passed ✅
```

---

## 🔗 Related Work

| Project | Focus | Stars |
|---------|-------|:-----:|
| [hackimov/turboquant-kv](https://github.com/hackimov/turboquant-kv) | Production: HF, vLLM, Triton, llama.cpp integration | ⭐ 35 |
| [OnlyTerp/turboquant](https://github.com/OnlyTerp/turboquant) | Reference implementation with vLLM scaffold | ⭐ 51 |
| **turboquant-lite** (this) | Clean, educational, paper-aligned, ~400 LOC | 🆕 |

---

## 📄 Citation

```bibtex
@inproceedings{zandieh2026turboquant,
  title     = {TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author    = {Zandieh, Amir and Daliri, Majid and Hadian, Majid and Mirrokni, Vahab},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2504.19874}
}
```

---

## ⚖️ License

MIT — see [LICENSE](LICENSE).

This is an **independent open-source implementation**. All credit for the algorithm design and theoretical analysis belongs to the original paper authors at Google Research and NYU.
