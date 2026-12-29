"""Experiment 45: LSTM forecasting of a noisy periodic time series."""
import numpy as np
import torch

torch.manual_seed(42)
torch.set_num_threads(1)
rng = np.random.default_rng(42)
t = np.arange(0, 50, 0.1)
series = (np.sin(t) + 0.25 * np.sin(0.3 * t) + rng.normal(0, 0.04, len(t))).astype("float32")
window = 20
X = np.array([series[i:i + window] for i in range(len(series) - window)])
y = np.array([series[i + window] for i in range(len(series) - window)])
cut = int(0.8 * len(X))
xt = torch.tensor(X[:cut, :, None])
yt = torch.tensor(y[:cut, None])
xv = torch.tensor(X[cut:, :, None])
yv = torch.tensor(y[cut:, None])
class Forecaster(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, 16, batch_first=True)
        self.output = torch.nn.Linear(16, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.output(out[:, -1])
model = Forecaster()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(60):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(xt), yt)
    loss.backward()
    optimizer.step()
with torch.no_grad():
    rmse = torch.sqrt(torch.nn.functional.mse_loss(model(xv), yv)).item()
print(f"One-step test RMSE: {rmse:.4f}")
