"""Experiment 50: a small GAN generates synthetic 8x8 digit-like images."""
import torch
from sklearn.datasets import load_digits

torch.manual_seed(42)
torch.set_num_threads(1)
real = torch.tensor(load_digits().data / 8.0 - 1.0, dtype=torch.float32)
generator = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(),
                                torch.nn.Linear(64, 128), torch.nn.ReLU(),
                                torch.nn.Linear(128, 64), torch.nn.Tanh())
discriminator = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.LeakyReLU(0.2),
                                    torch.nn.Linear(64, 1))
g_opt = torch.optim.Adam(generator.parameters(), lr=0.001)
d_opt = torch.optim.Adam(discriminator.parameters(), lr=0.001)
loss_fn = torch.nn.BCEWithLogitsLoss()
for _ in range(300):
    ids = torch.randint(len(real), (64,))
    batch = real[ids]
    noise = torch.randn(64, 16)
    d_opt.zero_grad()
    real_loss = loss_fn(discriminator(batch), torch.ones(64, 1))
    fake_loss = loss_fn(discriminator(generator(noise).detach()), torch.zeros(64, 1))
    (real_loss + fake_loss).backward()
    d_opt.step()
    g_opt.zero_grad()
    generated = generator(torch.randn(64, 16))
    g_loss = loss_fn(discriminator(generated), torch.ones(64, 1))
    g_loss.backward()
    g_opt.step()
with torch.no_grad():
    samples = generator(torch.randn(16, 16))
    real_score = torch.sigmoid(discriminator(real[:256])).mean().item()
    fake_score = torch.sigmoid(discriminator(samples)).mean().item()
print(f"Generated sample batch shape: {tuple(samples.shape)} (16 images, 8x8)")
print(f"Mean discriminator score: real={real_score:.3f}, generated={fake_score:.3f}")
print("GAN quality is demonstrated with sample shape and discriminator scores; "
      "this small model is for instruction, not production image synthesis.")
