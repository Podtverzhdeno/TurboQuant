"""
Benchmark: measure MSE and inner-product distortion vs paper theoretical bounds.
"""
import sys
sys.path.insert(0, ".")

import time
import torch
from turboquant_lite import TurboQuantMSE, TurboQuantProd, PAPER_MSE

DIMS = [64, 128, 256, 512]
N = 2000

def random_unit(n, d):
    x = torch.randn(n, d)
    return x / x.norm(dim=-1, keepdim=True)

def main():
    print("=" * 70)
    print("  TurboQuant-Lite Distortion Benchmark")
    print("=" * 70)

    # MSE benchmark across dimensions
    print("\n--- MSE Distortion (Algorithm 1) ---")
    print(f"{'Dim':>6} | {'Bits':>5} | {'MSE':>10} | {'Paper':>10} | {'Time (ms)':>10}")
    print("-" * 50)

    for dim in DIMS:
        x = random_unit(N, dim)
        for bits in [1, 2, 3, 4]:
            q = TurboQuantMSE(dim=dim, bits=bits, seed=42)
            t0 = time.perf_counter()
            compressed = q.quantize(x)
            x_hat = q.dequantize(compressed)
            elapsed = (time.perf_counter() - t0) * 1000
            mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
            print(f"{dim:>6} | {bits:>5} | {mse:>10.6f} | {PAPER_MSE[bits]:>10.3f} | {elapsed:>10.1f}")

    # Inner product benchmark
    print("\n--- Inner Product Distortion (Algorithm 2) ---")
    print(f"{'Dim':>6} | {'Bits':>5} | {'IP Dist':>10} | {'Bound':>10} | {'Time (ms)':>10}")
    print("-" * 55)

    for dim in DIMS:
        x = random_unit(N, dim)
        y = random_unit(N, dim)
        true_ip = (x * y).sum(dim=-1)
        for bits in [2, 3, 4]:
            q = TurboQuantProd(dim=dim, bits=bits, seed=42)
            t0 = time.perf_counter()
            compressed = q.quantize(x)
            x_hat = q.dequantize(compressed)
            elapsed = (time.perf_counter() - t0) * 1000
            approx_ip = (x_hat * y).sum(dim=-1)
            dist = ((true_ip - approx_ip) ** 2).mean().item()
            # Paper bound: ~{1.57, 0.56, 0.18} / d for bits 2,3,4
            print(f"{dim:>6} | {bits:>5} | {dist:>10.6f} | {1.57/dim:>10.6f} | {elapsed:>10.1f}")

    print("\nDone!")

if __name__ == "__main__":
    main()
