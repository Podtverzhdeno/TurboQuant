"""
TurboQuant-Lite demo — compress random vectors and measure distortion.
"""
import sys
sys.path.insert(0, ".")

import torch
from turboquant_lite import TurboQuantMSE, TurboQuantProd, PAPER_MSE

DIM = 128
N = 5000

def random_unit(n, d):
    x = torch.randn(n, d)
    return x / x.norm(dim=-1, keepdim=True)

def main():
    print("=" * 60)
    print("  TurboQuant-Lite Demo")
    print("  Vectors: %d x %d dimensions" % (N, DIM))
    print("=" * 60)

    x = random_unit(N, DIM)
    y = random_unit(N, DIM)
    true_ip = (x * y).sum(dim=-1)

    # Algorithm 1: TurboQuant_mse
    print("\n--- Algorithm 1: TurboQuant_mse ---")
    print(f"{'Bits':>5} | {'MSE':>10} | {'Paper':>10} | {'Ratio':>8} | {'Compression':>12}")
    print("-" * 55)

    for bits in [1, 2, 3, 4]:
        q = TurboQuantMSE(dim=DIM, bits=bits, seed=42)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
        paper = PAPER_MSE[bits]
        ratio = mse / paper
        compression = 32.0 / bits
        print(f"{bits:>5} | {mse:>10.6f} | {paper:>10.3f} | {ratio:>8.2f}x | {compression:>10.1f}x")

    # Algorithm 2: TurboQuant_prod
    print("\n--- Algorithm 2: TurboQuant_prod ---")
    print(f"{'Bits':>5} | {'IP Error':>10} | {'Bias':>10} | {'Compression':>12}")
    print("-" * 50)

    for bits in [2, 3, 4]:
        q = TurboQuantProd(dim=DIM, bits=bits, seed=42)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        approx_ip = (x_hat * y).sum(dim=-1)
        ip_error = ((true_ip - approx_ip) ** 2).mean().item()
        bias = (approx_ip - true_ip).mean().item()
        compression = 32.0 / bits
        print(f"{bits:>5} | {ip_error:>10.6f} | {bias:>+10.6f} | {compression:>10.1f}x")

    print("\nDone!")

if __name__ == "__main__":
    main()
