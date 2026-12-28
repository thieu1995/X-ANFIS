#!/usr/bin/env python
# Created by "Thieu" at 10:12, 17/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train GdAnfisRegressor on the diabetes dataset."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from xanfis import GdAnfisRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))
    target = StandardScaler().fit(y_train[:, None])
    y_train = target.transform(y_train[:, None])
    y_val = target.transform(y_val[:, None])

    model = GdAnfisRegressor(
        num_rules=5, mf_class="Gaussian", vanishing_strategy="blend", seed=42, verbose=False,
        epochs=30, batch_size=16, optim="Adam", optim_params={"lr": 0.01},
        early_stopping=True, n_patience=5, reg_lambda=None,
    )
    model.fit(X_train, y_train, validation_data=(X_val, y_val))
    predictions = target.inverse_transform(model.predict(X_test))
    print("Test metrics", model.evaluate(y_test, predictions, ["RMSE", "MAE", "R2", "WAPE"]))


if __name__ == "__main__":
    main()
