"""Experiment 43: recurrent network for sequential classification."""
import torch
import numpy as np
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
rng = np.random.default_rng(42)
X = rng.normal(size=(600, 12, 1)).astype("float32")
y = (X[:, 6:, 0].mean(axis=1) > 0).astype("int64")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
class SequenceClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = torch.nn.RNN(1, 12, batch_first=True)
        self.head = torch.nn.Linear(12, 2)
    def forward(self, x):
        sequence, _ = self.rnn(x)
        return self.head(sequence[:, -1])
network = SequenceClassifier()
xt = torch.tensor(X_train)
yt = torch.tensor(y_train)
optimizer = torch.optim.Adam(network.parameters(), lr=0.02)
for _ in range(35):
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(network(xt), yt)
    loss.backward()
    optimizer.step()
with torch.no_grad():
    pred = network(torch.tensor(X_test)).argmax(1).numpy()
print(f"RNN sequence-classification accuracy: {np.mean(pred == y_test):.3f}")
