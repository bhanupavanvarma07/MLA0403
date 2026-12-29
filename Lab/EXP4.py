"""Experiment 4: demonstrate overfitting with an unrestricted decision tree."""
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.35, random_state=42, stratify=y
)
model = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
print(f"Training accuracy: {accuracy_score(y_train, model.predict(X_train)):.3f}")
print(f"Testing accuracy:  {accuracy_score(y_test, model.predict(X_test)):.3f}")
print("A large train-test gap is evidence of overfitting.")
