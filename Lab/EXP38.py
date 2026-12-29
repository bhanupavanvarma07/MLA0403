"""Experiment 38: RBM unsupervised features followed by a digit classifier."""
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.25, random_state=42, stratify=y
)
model = make_pipeline(BernoulliRBM(n_components=64, learning_rate=0.03,
                                    n_iter=15, random_state=42),
                      LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
print(f"RBM feature + logistic regression accuracy: "
      f"{accuracy_score(y_test, model.predict(X_test)):.3f}")
