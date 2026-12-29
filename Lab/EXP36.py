"""Experiment 36: observe KNN performance as irrelevant dimensions are added."""
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 900
signal = rng.normal(size=(n, 2))
y = (signal[:, 0] + signal[:, 1] > 0).astype(int)
noise = rng.normal(size=(n, 100))
for dimensions in (2, 10, 30, 60, 102):
    X = np.column_stack((signal, noise[:, :dimensions - 2]))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    model = KNeighborsClassifier(n_neighbors=5).fit(scaler.transform(X_train), y_train)
    score = accuracy_score(y_test, model.predict(scaler.transform(X_test)))
    print(f"{dimensions:3d} features -> test accuracy {score:.3f}")
