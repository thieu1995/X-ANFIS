"""Select the number of Gaussian rules without exposing the test set."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xanfis import KMeansAnfisRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, random_state=42)
    scaler = StandardScaler().fit(X_train)
    model = KMeansAnfisRegressor(rule_counts=(1, 2, 4, 8), reg_lambda=1.0, seed=42)
    model.fit(scaler.transform(X_train), y_train, validation_data=(scaler.transform(X_val), y_val))
    print("Validation MSE by rule count", model.validation_losses_)
    print("Selected rules", model.num_rules_)
    print("Test metrics", model.evaluate(y_test, model.predict(scaler.transform(X_test)), ["RMSE", "MAE", "R2"]))


if __name__ == "__main__":
    main()
