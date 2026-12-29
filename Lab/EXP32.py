"""Experiment 32: multilayer perceptrons for binary and multiclass classification."""
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

for name, loader in (("binary", load_breast_cancer), ("multiclass", load_iris)):
    X, y = loader(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = make_pipeline(StandardScaler(),
                          MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800,
                                        early_stopping=True, random_state=42))
    model.fit(X_train, y_train)
    print(f"{name} MLP accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")
