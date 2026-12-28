#!/usr/bin/env python
# Created by "Thieu" at 09:56, 14/04/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train BioAnfisClassifier on the breast cancer dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from xanfis import BioAnfisClassifier


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev)
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))

    model = BioAnfisClassifier(
        num_rules=5, mf_class="Gaussian", vanishing_strategy="blend", seed=42, verbose=False,
        optim="OriginalGWO", optim_params={"epoch": 5, "pop_size": 10}, reg_lambda=0.1,
        obj_name="CEL", mode="single",
    )
    model.fit(X_train, y_train, validation_data=(X_val, y_val))
    print("Test metrics", model.evaluate(y_test, model.predict(X_test), ["AS", "BAS", "F1S"]))
    print("Probability metrics", model.evaluate(y_test, model.predict_proba(X_test), ["CEL", "APS", "ECE"]))


if __name__ == "__main__":
    main()
