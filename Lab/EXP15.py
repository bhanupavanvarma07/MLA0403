"""Experiment 15: segment a sample handwritten digit into pixel clusters."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits

image = load_digits().images[0]
pixels = image.reshape(-1, 1)
labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(pixels)
segmented = labels.reshape(image.shape)
fig, axes = plt.subplots(1, 2, figsize=(6, 3))
axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original digit")
axes[1].imshow(segmented, cmap="viridis")
axes[1].set_title("3-cluster segmentation")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig("EXP15_segmentation.png", dpi=120)
print("Segment pixel counts:", dict(zip(*np.unique(labels, return_counts=True))))
print("Saved segmentation visualization to EXP15_segmentation.png")
