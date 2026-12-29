"""Experiment 44: compare unidirectional and bidirectional sequence models."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
torch.set_num_threads(1)
rng = np.random.default_rng(42)
X = rng.normal(size=(600, 12, 1)).astype("float32")
y = (X[:, :, 0].mean(axis=1) > 0).astype("int64")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
for bidirectional in (False, True):
    rnn = torch.nn.RNN(1, 12, batch_first=True, bidirectional=bidirectional)
    head = torch.nn.Linear(12 * (2 if bidirectional else 1), 2)
    class Model(torch.nn.Module):
        def __init__(self, recurrent, classifier):
            super().__init__()
            self.rnn, self.head = recurrent, classifier
        def forward(self, x):
            _, h = self.rnn(x)
            state = torch.cat((h[-2], h[-1]), dim=1) if self.rnn.bidirectional else h[-1]
            return self.head(state)
    model = Model(rnn, head)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    xt, yt = torch.tensor(X_train), torch.tensor(y_train)
    for _ in range(35):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(xt), yt)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = model(torch.tensor(X_test)).argmax(1).numpy()
    print(f"{'BiRNN' if bidirectional else 'RNN'} accuracy: {np.mean(pred == y_test):.3f}")
