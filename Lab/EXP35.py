"""Experiment 35: compare ReLU, Leaky ReLU and ELU hidden activations."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score
from ml_lab_utils import make_dataset

torch.set_num_threads(1)
X_train, X_test, y_train, y_test = make_dataset("moons", n_samples=600)
for name, activation in (("ReLU", torch.nn.ReLU),
                         ("LeakyReLU", torch.nn.LeakyReLU),
                         ("ELU", torch.nn.ELU)):
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(2, 16), activation(),
                                torch.nn.Linear(16, 16), activation(),
                                torch.nn.Linear(16, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train[:, None], dtype=torch.float32)
    for _ in range(150):
        optimizer.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = (model(torch.tensor(X_test, dtype=torch.float32)).ravel() >= 0).numpy()
    print(f"{name:10s} test accuracy: {accuracy_score(y_test, pred):.3f}")
