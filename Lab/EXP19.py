"""Experiment 19: circular data, ReLU, 3x2 hidden units, lr=0.1."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("circles", 0.1, "relu", hidden_layers=3, neurons=2)
