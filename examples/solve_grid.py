"""Solve a 2-D five-point system on Vulkan and check the residual in NumPy."""
import os
from time import perf_counter

os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"

import numpy as np
import iristensor as iris


def main():
    print("Vulkan device:", iris.device_name())
    rhs = np.ones((512, 512), dtype=np.float32)
    diagonal, steps = 5.0, 64
    start = perf_counter()
    x, seconds = iris.jacobi2d(rhs, steps=steps, diagonal=diagonal, profile=True)
    elapsed = perf_counter() - start

    # Outside the grid, the solution is zero. Check A @ x - rhs without building A.
    pad = np.pad(x.astype(np.float64), 1)
    neighbors = pad[1:-1, :-2] + pad[1:-1, 2:] + pad[:-2, 1:-1] + pad[2:, 1:-1]
    residual = diagonal * pad[1:-1, 1:-1] - neighbors - rhs
    maximum = np.max(np.abs(residual))
    print(f"Grid: {x.shape} | steps: {steps} | center: {x[256, 256]:.7f}")
    print(f"Iterations: {seconds * 1000:.3f} ms | full call: {elapsed * 1000:.3f} ms")
    print(f"Max absolute residual: {maximum:.3e}")
    if not np.isfinite(maximum) or maximum > 1e-4:
        raise RuntimeError("Residual exceeds 1e-4 for this example.")
    print("PASS | residual within 1e-4")


if __name__ == "__main__":
    main()
