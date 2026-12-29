"""Experiment 29: multiclass data, ReLU, 3x3 hidden units, lr=0.03."""
from ml_lab_utils import train_torch_mlp

train_torch_mlp("blobs", 0.03, "relu", hidden_layers=3, neurons=3)
