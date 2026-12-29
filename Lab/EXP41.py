"""Experiment 41: transfer learned digit features to a fresh classification head."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X.reshape(-1, 1, 8, 8) / 16.0, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)
train_ids, test_ids = train_test_split(range(len(y)), test_size=0.25,
                                       random_state=42, stratify=y)
source_ids, target_ids = train_test_split(train_ids, test_size=0.4,
                                          random_state=42, stratify=y[train_ids])
features = torch.nn.Sequential(torch.nn.Conv2d(1, 12, 3, padding=1), torch.nn.ReLU(),
                               torch.nn.MaxPool2d(2), torch.nn.Flatten(),
                               torch.nn.Linear(12 * 4 * 4, 24), torch.nn.ReLU())
source_model = torch.nn.Sequential(features, torch.nn.Linear(24, 10))
optimizer = torch.optim.Adam(source_model.parameters(), lr=0.01)
for _ in range(12):
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(source_model(X[source_ids]), y[source_ids])
    loss.backward()
    optimizer.step()
for parameter in features.parameters():
    parameter.requires_grad = False
head = torch.nn.Linear(24, 10)
optimizer = torch.optim.Adam(head.parameters(), lr=0.02)
with torch.no_grad():
    target_features = features(X[target_ids])
    test_features = features(X[test_ids])
for _ in range(40):
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(head(target_features), y[target_ids])
    loss.backward()
    optimizer.step()
with torch.no_grad():
    acc = (head(test_features).argmax(1) == y[test_ids]).float().mean().item()
print(f"Frozen transferred feature extractor + new head test accuracy: {acc:.3f}")
