"""Experiment 46: encoder-decoder LSTM learns to reverse short integer sequences."""
import torch
import numpy as np

torch.manual_seed(42)
torch.set_num_threads(1)
rng = np.random.default_rng(42)
vocab, length = 12, 5
data = rng.integers(1, vocab, size=(500, length))
X = torch.tensor(data, dtype=torch.long)
Y = torch.tensor(data[:, ::-1].copy(), dtype=torch.long)
class Seq2Seq(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, 16)
        self.encoder = torch.nn.LSTM(16, 32, batch_first=True)
        self.decoder = torch.nn.LSTM(16, 32, batch_first=True)
        self.output = torch.nn.Linear(32, vocab)
    def forward(self, source, target):
        _, state = self.encoder(self.embedding(source))
        decoded, _ = self.decoder(self.embedding(target), state)
        return self.output(decoded)
model = Seq2Seq()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(90):
    optimizer.zero_grad()
    logits = model(X[:400], Y[:400])
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), Y[:400].reshape(-1))
    loss.backward()
    optimizer.step()
with torch.no_grad():
    pred = model(X[400:], Y[400:]).argmax(-1)
    exact = (pred == Y[400:]).all(dim=1).float().mean().item()
print(f"Sequence reversal exact-match accuracy: {exact:.3f}")
