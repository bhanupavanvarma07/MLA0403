"""Experiment 33: train an XOR classifier with explicit backpropagation."""
import numpy as np

rng = np.random.default_rng(7)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)
W1 = rng.normal(0, 0.8, (2, 4))
b1 = np.zeros((1, 4))
W2 = rng.normal(0, 0.8, (4, 1))
b2 = np.zeros((1, 1))
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
for _ in range(12000):
    hidden = np.tanh(X @ W1 + b1)
    output = sigmoid(hidden @ W2 + b2)
    delta2 = (output - y) / len(X)
    delta1 = (delta2 @ W2.T) * (1 - hidden**2)
    W2 -= 0.5 * hidden.T @ delta2
    b2 -= 0.5 * delta2.sum(axis=0, keepdims=True)
    W1 -= 0.5 * X.T @ delta1
    b1 -= 0.5 * delta1.sum(axis=0, keepdims=True)
probabilities = sigmoid(np.tanh(X @ W1 + b1) @ W2 + b2)
print("XOR predictions:", (probabilities >= 0.5).astype(int).ravel().tolist())
print(f"Training accuracy: {np.mean((probabilities >= 0.5) == y):.3f}")
