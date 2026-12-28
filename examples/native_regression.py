"""Fit y = 2*x1 - 3*x2 + 1 with IrisTensor and Vulkan, without PyTorch."""
import os
from pathlib import Path
import tempfile

os.environ["IRISTENSOR_CUDA_COMPAT"] = "0"
import numpy as np
import iristensor as iris


def dataset(rows):
    # Each row is [x1, x2, y]. Keep the target as a column, shape (N, 1).
    table = np.asarray(rows, dtype=np.float32)
    return iris.tensor(table[:, :2]), iris.tensor(table[:, 2:3])


def main():
    print("Vulkan device:", iris.device_name())
    iris.manual_seed(42)

    # Replace both tables with your own training and held-out examples.
    x, y = dataset([
        [-1, -1, 2], [-1, 1, -4], [1, -1, 6], [1, 1, 0],
        [-1, 0, -1], [1, 0, 3], [0, -1, 4], [0, 1, -2],
    ])
    x_val, y_val = dataset([[0, 0, 1], [2, 1, 2], [-1, 2, -7], [0.5, 0.5, 0.5]])
    model = iris.nn.Linear(2, 1)
    optimizer = iris.optim.SGD(model.parameters(), lr=0.2)

    for step in range(1, 41):
        with iris.batch():
            optimizer.zero_grad()
            prediction = model(x)
            loss = iris.mse_loss(prediction, y)
            loss.backward()
            optimizer.step()
        if step == 1 or step % 10 == 0:
            print(f"Step {step:2d} | training MSE before update: {loss.item():.6g}")

    query = iris.tensor([[3, 1]])
    with iris.no_grad():
        val_loss = iris.mse_loss(model(x_val), y_val)
        print(f"Validation MSE: {val_loss.item():.6g}")
        original = model(query).item()

    # Each run gets a new directory. Save only the learned weights and bias.
    path = Path(tempfile.mkdtemp(prefix="iris_vk_regression_", dir=".")) / "weights.npz"
    state = model.state_dict()
    print("Weights:", state["weight"][0], "Bias:", state["bias"].item())
    with path.open("xb") as f:
        np.savez(f, **state)
    print("Saved:", path.resolve())

    restored = iris.nn.Linear(2, 1)
    with np.load(path, allow_pickle=False) as saved:
        restored.load_state_dict(saved)
    with iris.no_grad():
        result = restored(query).item()
    if not np.isclose(result, original):
        raise RuntimeError("Prediction changed after reloading the weights.")
    print(f"Reloaded model prediction for [3, 1]: {result:.4f}")


if __name__ == "__main__":
    main()
