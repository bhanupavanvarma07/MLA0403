"""Experiment 30: circular data, tanh, 3x3 hidden units, lr=0.1."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("circles", 0.1, "tanh", hidden_layers=3, neurons=3)
