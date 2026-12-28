"""Learn a nonlinear decision boundary with three stacked ANFIS blocks."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from xanfis import DeepAnfisClassifier


def main():
    X, y = make_moons(n_samples=400, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42, test_size=0.2)
    model = DeepAnfisClassifier(hidden_dims=(6, 4), num_rules=4, epochs=30, seed=42, verbose=False,
                                optim_params={"lr": 0.01}, valid_rate=0.2)
    model.fit(X_train, y_train)
    print(model.evaluate(y_test, model.predict_proba(X_test), ["BAS", "APS", "ECE"]))


if __name__ == "__main__":
    main()
