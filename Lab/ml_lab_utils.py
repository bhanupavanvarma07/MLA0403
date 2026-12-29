"""Shared, lightweight helpers for the numbered machine-learning experiments."""

import numpy as np
import torch
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def make_dataset(kind="blobs", n_samples=600, random_state=42, centers=3):
    """Return scaled train/test data for binary, circular, spiral, or multiclass tasks."""
    if kind == "circles":
        X, y = make_circles(n_samples=n_samples, noise=0.08, factor=0.45,
                            random_state=random_state)
    elif kind == "moons":
        X, y = make_moons(n_samples=n_samples, noise=0.12, random_state=random_state)
    elif kind == "spiral":
        rng = np.random.default_rng(random_state)
        n = n_samples // 2
        radius = np.linspace(0.05, 1.0, n)
        angle = 4 * np.pi * radius
        arm1 = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        arm2 = -arm1
        X = np.vstack((arm1, arm2)) + rng.normal(0, 0.06, (2 * n, 2))
        y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    elif kind == "binary":
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=1.4,
                          random_state=random_state)
    else:
        X, y = make_blobs(n_samples=n_samples, centers=centers, cluster_std=1.4,
                          random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    return (scaler.fit_transform(X_train), scaler.transform(X_test),
            y_train, y_test)


def train_torch_mlp(kind, learning_rate, activation, hidden_layers,
                    neurons, epochs=120, seed=42):
    """Train a small fully connected classifier with PyTorch backpropagation."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    X_train, X_test, y_train, y_test = make_dataset(kind, random_state=seed)
    classes = np.unique(y_train)
    multi = len(classes) > 2
    widths = [2] + [neurons] * hidden_layers + [len(classes) if multi else 1]
    activations = {
        "linear": torch.nn.Identity,
        "relu": torch.nn.ReLU,
        "sigmoid": torch.nn.Sigmoid,
        "tanh": torch.nn.Tanh,
    }
    layers = []
    for i in range(len(widths) - 1):
        layers.append(torch.nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(activations[activation]())
    model = torch.nn.Sequential(*layers)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss() if multi else torch.nn.BCEWithLogitsLoss()
    xt = torch.tensor(X_train, dtype=torch.float32)
    xv = torch.tensor(X_test, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long if multi else torch.float32)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(xt)
        loss = loss_fn(logits, yt if multi else yt.reshape(-1, 1))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred_train = model(xt)
        pred_test = model(xv)
        if multi:
            pred_train = pred_train.argmax(dim=1).numpy()
            pred_test = pred_test.argmax(dim=1).numpy()
        else:
            pred_train = (pred_train.reshape(-1).numpy() >= 0).astype(int)
            pred_test = (pred_test.reshape(-1).numpy() >= 0).astype(int)
    train_acc = np.mean(pred_train == y_train)
    test_acc = np.mean(pred_test == y_test)
    print(f"Dataset={kind}, activation={activation}, lr={learning_rate}, "
          f"hidden={hidden_layers}x{neurons}")
    print(f"Training accuracy: {train_acc:.3f}; test accuracy: {test_acc:.3f}")
    return model, (X_train, X_test, y_train, y_test), (train_acc, test_acc)
