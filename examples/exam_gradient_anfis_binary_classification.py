#!/usr/bin/env python
# Created by "Thieu" at 08:24, 25/10/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train GdAnfisClassifier on the breast cancer dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from xanfis import GdAnfisClassifier


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev)
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))

    model = GdAnfisClassifier(
        num_rules=5, mf_class="Gaussian", vanishing_strategy="blend", seed=42, verbose=False,
        epochs=30, batch_size=16, optim="Adam", optim_params={"lr": 0.01},
        early_stopping=True, n_patience=5, reg_lambda=None,
    )
    model.fit(X_train, y_train, validation_data=(X_val, y_val))
    print("Test metrics", model.evaluate(y_test, model.predict(X_test), ["AS", "BAS", "F1S"]))
    print("Probability metrics", model.evaluate(y_test, model.predict_proba(X_test), ["CEL", "APS", "ECE"]))


if __name__ == "__main__":
    main()
