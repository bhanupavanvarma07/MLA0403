"""Experiment 37: undercomplete autoencoder for digit feature extraction."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(42)
torch.set_num_threads(1)
X = MinMaxScaler().fit_transform(load_digits().data).astype("float32")
X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)
model = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(),
                            torch.nn.Linear(32, 8), torch.nn.ReLU(),
                            torch.nn.Linear(8, 32), torch.nn.ReLU(),
                            torch.nn.Linear(32, 64), torch.nn.Sigmoid())
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
xt = torch.tensor(X_train)
for _ in range(80):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(xt), xt)
    loss.backward()
    optimizer.step()
with torch.no_grad():
    test = torch.tensor(X_test)
    encoded = model[:3](test)
    error = torch.nn.functional.mse_loss(model(test), test).item()
print(f"Latent representation shape: {tuple(encoded.shape)}")
print(f"Test reconstruction MSE: {error:.4f}")
