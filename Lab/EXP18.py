"""Experiment 18: multiclass, linear activation, 2x2 hidden units, lr=0.01."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("blobs", 0.01, "linear", hidden_layers=2, neurons=2)
