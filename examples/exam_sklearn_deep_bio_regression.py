"""Compare Deep and Bio ANFIS regressors on diabetes data in original target units."""

from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xanfis import BioAnfisRegressor, DeepAnfisRegressor


def main():
    seed = 42
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    deep = DeepAnfisRegressor(num_rules=3, epochs=10, batch_size=32, optim_params={"lr": 0.01},
                              valid_rate=None, early_stopping=False, seed=seed, verbose=False)
    bio = BioAnfisRegressor(num_rules=3, optim="OriginalGWO", obj_name="MSE",
                            mode="single", reg_lambda=0.1, seed=seed, verbose=False)
    pipe = Pipeline([("scale", StandardScaler()), ("model", deep)])
    # GridSearchCV clones this wrapper so both scalers fit only on each training fold.
    estimator = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    grid = [
        {"regressor__model": [deep], "regressor__model__hidden_dims": [(4,), (6, 3)]},
        {"regressor__model": [bio], "regressor__model__optim_params": [
            {"epoch": 2, "pop_size": 6}, {"epoch": 3, "pop_size": 8},
        ]},
    ]
    inner = KFold(n_splits=3, shuffle=True, random_state=seed)
    search = GridSearchCV(estimator, grid, cv=inner, scoring="neg_mean_absolute_error",
                          n_jobs=1, error_score="raise")
    outer = KFold(n_splits=3, shuffle=True, random_state=seed + 1)
    predictions = cross_val_predict(search, X_dev, y_dev, cv=outer, n_jobs=1)
    print("Out-of-fold MAE", mean_absolute_error(y_dev, predictions))

    search.fit(X_dev, y_dev)
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        settings = {key: value for key, value in params.items() if key != "regressor__model"}
        print(type(params["regressor__model"]).__name__, settings, "inner CV MAE", -score)
    print("Selected regressor", search.best_params_)
    print("Test MAE", mean_absolute_error(y_test, search.predict(X_test)))


if __name__ == "__main__":
    main()
