"""Learn which half of a 16x16 grayscale image is brighter. No downloads."""
import torch
from torch import nn
import iristensor as iris


def mm_count():
    return iris.stats()["kernels"].get("mm", 0)


def main():
    status = iris.cuda_compat_status()
    if not status["enabled"]:
        raise SystemExit(f"IrisTensor CUDA routing is inactive: {status['reason']}")
    device = iris.device_info()
    print(f"Vulkan device: {device['name']} ({device['type']}, vendor 0x{device['vendor_id']:04x})")
    if device["type"] == "cpu":
        print("Warning: software Vulkan is running on the CPU.")
    print("Native CUDA available:", torch.cuda.is_available())

    # Add a brightness signal, then label each image by its actual pixel means.
    torch.manual_seed(42)
    images = 0.7 * torch.rand(512, 16, 16)
    images[::2, :8] += 0.3
    images[1::2, 8:] += 0.3
    labels = (images[:, :8].mean((1, 2)) > images[:, 8:].mean((1, 2))).long()
    x = (images.flatten(1) - 0.5).cuda()
    y = labels.cuda()
    model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2)).cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    # This small classifier uses the layer-by-layer bridge.
    print("Vulkan: linear matrix products, forward bias addition, backward matrix products.")
    print(f"PyTorch storage: {x.device}. ReLU, bias gradients, cross-entropy and Adam use CPU.")
    for step in range(1, 21):
        optimizer.zero_grad(set_to_none=True)
        before = mm_count()
        loss = criterion(model(x), y)
        middle = mm_count()
        loss.backward()
        after = mm_count()
        optimizer.step()
        if middle - before < 2 or after - middle < 3:
            raise RuntimeError("Expected Vulkan matrix products in both forward and backward.")
        if step == 1 or step % 5 == 0:
            print(f"Step {step:2d} | loss {loss.item():.5f} | "
                  f"Vulkan matmuls: forward {middle-before}, backward {after-middle}")

    model.eval()
    with torch.no_grad():
        accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
    print(f"Training accuracy (same 512 images): {accuracy:.2%}")
    print("Learning demo only. Dispatch counts do not measure speedup.")


if __name__ == "__main__":
    main()
