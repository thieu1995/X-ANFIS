"""Evaluate regression in original target units with fold-specific feature and target scaling."""

from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xanfis import DataTransformer, RlsAnfisRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = make_pipeline(DataTransformer("standard"), RlsAnfisRegressor(num_rules=3, seed=42))
    model = TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = cross_validate(model, X_dev, y_dev, cv=cv, scoring=["r2", "neg_mean_absolute_error"],
                             n_jobs=1, error_score="raise")
    print("Mean CV MAE", -results["test_neg_mean_absolute_error"].mean())
    print("Mean CV R2", results["test_r2"].mean())
    model.fit(X_dev, y_dev)
    print("Test R2", model.score(X_test, y_test))


if __name__ == "__main__":
    main()
