"""Experiment 25: binary data, ReLU, 3x2 hidden units, lr=0.001."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("binary", 0.001, "relu", hidden_layers=3, neurons=2)
