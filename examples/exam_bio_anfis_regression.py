#!/usr/bin/env python
# Created by "Thieu" at 09:56, 14/04/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train BioAnfisRegressor on the diabetes dataset."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from xanfis import BioAnfisRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))
    target = StandardScaler().fit(y_train[:, None])
    y_train = target.transform(y_train[:, None])
    y_val = target.transform(y_val[:, None])

    model = BioAnfisRegressor(
        num_rules=5, mf_class="Gaussian", vanishing_strategy="blend", seed=42, verbose=False,
        optim="OriginalGWO", optim_params={"epoch": 5, "pop_size": 10}, reg_lambda=0.1,
        obj_name="MSE", mode="single",
    )
    model.fit(X_train, y_train, validation_data=(X_val, y_val))
    predictions = target.inverse_transform(model.predict(X_test))
    print("Test metrics", model.evaluate(y_test, predictions, ["RMSE", "MAE", "R2", "WAPE"]))


if __name__ == "__main__":
    main()
