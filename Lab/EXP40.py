"""Experiment 40: compact AlexNet-style and residual CNNs on 8x8 digits."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X.reshape(-1, 1, 8, 8) / 16.0, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)
tr, te = train_test_split(range(len(y)), test_size=0.25, random_state=42, stratify=y)

class ResidualBlock(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, channels, 3, padding=1)
    def forward(self, x):
        return torch.relu(x + self.conv(torch.relu(x)))

models = {
    "AlexNet-style": torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.ReLU(),
        torch.nn.MaxPool2d(2), torch.nn.Conv2d(16, 32, 3, padding=1),
        torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Flatten(),
        torch.nn.Linear(32 * 2 * 2, 10)),
    "ResNet-style": torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 3, padding=1), ResidualBlock(16),
        torch.nn.MaxPool2d(2), ResidualBlock(16), torch.nn.MaxPool2d(2),
        torch.nn.Flatten(), torch.nn.Linear(16 * 2 * 2, 10))
}
for name, model in models.items():
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(8):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(X[tr]), y[tr])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        acc = (model(X[te]).argmax(1) == y[te]).float().mean().item()
    print(f"{name} test accuracy: {acc:.3f}")
