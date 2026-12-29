"""Experiment 48: compare undercomplete and weight-regularized autoencoders."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
X = torch.tensor(load_digits().data / 16.0, dtype=torch.float32)
train_ids, test_ids = train_test_split(range(len(X)), test_size=0.25, random_state=42)
for name, penalty in (("undercomplete", 0.0), ("regularized", 1e-3)):
    model = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(),
                                torch.nn.Linear(32, 12), torch.nn.ReLU(),
                                torch.nn.Linear(12, 32), torch.nn.ReLU(),
                                torch.nn.Linear(32, 64), torch.nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=penalty)
    for _ in range(70):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(X[train_ids]), X[train_ids])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        error = torch.nn.functional.mse_loss(model(X[test_ids]), X[test_ids]).item()
    print(f"{name:14s} test reconstruction MSE: {error:.4f}")
