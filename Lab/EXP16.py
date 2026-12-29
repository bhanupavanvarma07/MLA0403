"""Experiment 16: compare a linearly separable dataset with circular data."""
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from ml_lab_utils import make_dataset

for kind in ("binary", "circles"):
    X_train, X_test, y_train, y_test = make_dataset(kind, n_samples=500)
    model = SVC(kernel="linear").fit(X_train, y_train)
    print(f"{kind:8s} linear-SVM test accuracy: "
          f"{accuracy_score(y_test, model.predict(X_test)):.3f}")
print("The blob classes are linearly separable; concentric circles are not.")
