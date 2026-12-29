"""Experiment 49: stacked RBMs (a small DBN-style feature learner) on digits."""
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import Pipeline

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.25, random_state=42, stratify=y
)
dbn = Pipeline([
    ("rbm1", BernoulliRBM(n_components=64, learning_rate=0.03, n_iter=10,
                          random_state=1, verbose=False)),
    ("rbm2", BernoulliRBM(n_components=32, learning_rate=0.03, n_iter=10,
                          random_state=2, verbose=False)),
    ("classifier", LogisticRegression(max_iter=1000))
])
dbn.fit(X_train, y_train)
print(f"Stacked-RBM pattern-recognition accuracy: "
      f"{accuracy_score(y_test, dbn.predict(X_test)):.3f}")
