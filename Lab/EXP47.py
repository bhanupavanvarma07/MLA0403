"""Experiment 47: train a recurrent network; loss.backward performs BPTT."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
rng = np.random.default_rng(42)
X = rng.normal(size=(500, 10, 1)).astype("float32")
y = (X[:, :, 0].sum(axis=1) > 0).astype("int64")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
class RNNClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = torch.nn.RNN(1, 16, batch_first=True)
        self.output = torch.nn.Linear(16, 2)
    def forward(self, x):
        _, hidden = self.rnn(x)
        return self.output(hidden[-1])
model = RNNClassifier()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
xt, yt = torch.tensor(X_train), torch.tensor(y_train)
for _ in range(40):
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(xt), yt)
    loss.backward()  # Autograd propagates gradients through all recurrent time steps.
    optimizer.step()
with torch.no_grad():
    pred = model(torch.tensor(X_test)).argmax(1).numpy()
print(f"RNN with BPTT test accuracy: {np.mean(pred == y_test):.3f}")
