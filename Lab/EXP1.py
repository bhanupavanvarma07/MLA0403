"""Experiment 1: build a confusion matrix and evaluate a classifier."""
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
)
model = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
predictions = model.predict(X_test)
matrix = confusion_matrix(y_test, predictions)
print("Confusion matrix (rows=actual, columns=predicted):\n", matrix)
print(classification_report(y_test, predictions, target_names=data.target_names))
ConfusionMatrixDisplay(matrix, display_labels=data.target_names).plot()
