"""Experiment 42: compare conventional convolution blocks with a dense block."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X.reshape(-1, 1, 8, 8) / 16.0, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)
tr, te = train_test_split(range(len(y)), test_size=0.25, random_state=42, stratify=y)

class DenseDigitNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Conv2d(1, 8, 3, padding=1)
        self.second = torch.nn.Conv2d(9, 8, 3, padding=1)
        self.pool = torch.nn.MaxPool2d(2)
        self.output = torch.nn.Linear(8 * 4 * 4, 10)
    def forward(self, x):
        first = torch.relu(self.first(x))
        dense = torch.relu(self.second(torch.cat((x, first), dim=1)))
        return self.output(self.pool(dense).flatten(1))

models = {
    "conventional CNN": torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.ReLU(),
        torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(8 * 4 * 4, 10)),
    "dense-block CNN": DenseDigitNet()
}
for name, model in models.items():
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(8):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(X[tr]), y[tr])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        score = (model(X[te]).argmax(1) == y[te]).float().mean().item()
    print(f"{name} test accuracy: {score:.3f}")
