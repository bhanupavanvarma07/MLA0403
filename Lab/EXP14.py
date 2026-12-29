"""Experiment 14: gradient descent convergence for one-dimensional regression."""
import numpy as np

rng = np.random.default_rng(42)
x = np.linspace(-2, 2, 100)
y = 3.0 * x + 1.5 + rng.normal(0, 0.25, x.size)
weights = np.zeros(2)  # slope and intercept
history = []
for step in range(1000):
    prediction = weights[0] * x + weights[1]
    error = prediction - y
    gradient = np.array([2 * np.mean(error * x), 2 * np.mean(error)])
    weights -= 0.05 * gradient
    history.append(np.mean(error**2))
print(f"Estimated slope={weights[0]:.3f}, intercept={weights[1]:.3f}")
print(f"MSE: start={history[0]:.4f}, end={history[-1]:.4f}")
print("Loss decreased:", history[-1] < history[0])
