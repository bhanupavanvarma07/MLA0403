"""Experiment 17: circular data, linear activation, 2x3 hidden units, lr=0.03."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("circles", 0.03, "linear", hidden_layers=2, neurons=3)
