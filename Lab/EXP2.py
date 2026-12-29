"""Experiment 2: binary confusion matrix with precision, recall and F1."""
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Labels: 0=malignant, 1=benign")
print("Confusion matrix:\n", confusion_matrix(y_test, pred, labels=[0, 1]))
print(classification_report(y_test, pred, target_names=["malignant", "benign"]))
