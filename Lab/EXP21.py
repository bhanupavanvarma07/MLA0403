"""Experiment 21: spiral data, sigmoid, 3x3 hidden units, lr=0.1."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("spiral", 0.1, "sigmoid", hidden_layers=3, neurons=3)
