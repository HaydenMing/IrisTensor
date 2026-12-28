"""Multiply two matrices on Intel integrated graphics and verify the result."""
import os

os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"

import numpy as np
import iristensor as iris


def main():
    device = iris.device_info()
    print(f"IrisTensor {iris.__version__} | {device['name']} | {device['type']}")
    if device["type"] != "integrated" or device["vendor_id"] != 0x8086:
        raise SystemExit("Expected Intel integrated graphics. Check IRISTENSOR_DEVICE.")

    a = iris.tensor([[1, 2], [3, 4]])
    b = iris.tensor([[5, 6], [7, 8]])
    before = iris.stats()["kernels"].get("mm", 0)
    c = a @ b
    result = c.numpy()
    count = iris.stats()["kernels"].get("mm", 0) - before
    print(result)
    np.testing.assert_array_equal(result, [[19, 22], [43, 50]])
    if count < 1:
        raise RuntimeError("No completed Vulkan matrix product was recorded.")
    print(f"PASS | Vulkan matrix products: {count}")


if __name__ == "__main__":
    main()
