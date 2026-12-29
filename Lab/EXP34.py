"""Experiment 34: compare batch, stochastic and mini-batch gradient descent."""
import numpy as np

rng = np.random.default_rng(42)
X = rng.uniform(-2, 2, (240, 1))
y = 4 * X[:, 0] - 1 + rng.normal(0, 0.3, len(X))

def train(mode):
    w, b = 0.0, 0.0
    for _ in range(80):
        order = rng.permutation(len(X))
        batch_size = len(X) if mode == "batch" else (1 if mode == "stochastic" else 24)
        for start in range(0, len(X), batch_size):
            ids = order[start:start + batch_size]
            error = w * X[ids, 0] + b - y[ids]
            w -= 0.03 * 2 * np.mean(error * X[ids, 0])
            b -= 0.03 * 2 * np.mean(error)
    return float(np.mean((w * X[:, 0] + b - y) ** 2)), w, b

for method in ("batch", "stochastic", "mini-batch"):
    mse, slope, intercept = train(method)
    print(f"{method:12s} MSE={mse:.4f}, slope={slope:.3f}, intercept={intercept:.3f}")
