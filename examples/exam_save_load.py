"""Save a trusted estimator and reuse it for prediction."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xanfis import GdAnfisRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    model = GdAnfisRegressor(epochs=3, seed=42, verbose=False).fit(X_train, y_train)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "diabetes.pkl"
        model.save_model(path)
        restored = GdAnfisRegressor.load_model(path)
        np.testing.assert_allclose(restored.predict(X_test), model.predict(X_test))
        print("Predictions match after reloading.")


if __name__ == "__main__":
    main()
