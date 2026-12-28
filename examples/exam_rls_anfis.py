"""Forecast a synthetic stream using earlier observations only."""

import numpy as np
from xanfis import RlsAnfisRegressor


def main():
    series = np.sin(np.arange(301) * 0.1)
    X = np.column_stack((series[:-2], series[1:-1]))
    y = series[2:]
    model = RlsAnfisRegressor(num_rules=3, reg_lambda=0.01, forgetting_factor=0.995, seed=42)
    for start in range(0, 240, 20):
        model.partial_fit(X[start:start + 20], y[start:start + 20])
    print(model.evaluate(y[240:], model.predict(X[240:]), ["RMSE", "MAE"]))


if __name__ == "__main__":
    main()
