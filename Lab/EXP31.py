"""Experiment 31: maximum-likelihood estimates for a Gaussian model."""
import numpy as np

rng = np.random.default_rng(42)
observations = rng.normal(loc=12.0, scale=2.5, size=1000)
mle_mean = observations.mean()
mle_variance = np.mean((observations - mle_mean) ** 2)  # Gaussian MLE uses n.
print(f"MLE mean: {mle_mean:.3f}")
print(f"MLE variance: {mle_variance:.3f}")
print(f"MLE standard deviation: {np.sqrt(mle_variance):.3f}")
