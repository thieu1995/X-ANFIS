"""Run scikit-learn's estimator checks with small deterministic training budgets.

Run separately from the multi-version pytest suite because the checks depend on
the installed scikit-learn version. CI uses the Python 3.12 environment.
"""

from sklearn.utils.estimator_checks import check_estimator

from xanfis import (
    AnfisClassifier, AnfisRegressor, BioAnfisClassifier, BioAnfisRegressor, DataTransformer,
    DeepAnfisClassifier, DeepAnfisRegressor, GdAnfisClassifier, GdAnfisRegressor,
    KMeansAnfisClassifier, KMeansAnfisRegressor, RlsAnfisClassifier, RlsAnfisRegressor,
)


def estimators():
    yield DataTransformer()
    for cls in AnfisClassifier, AnfisRegressor:
        yield cls(epochs=1, valid_rate=None, reg_lambda=0.1, verbose=False)
    for cls in GdAnfisClassifier, GdAnfisRegressor:
        yield cls(epochs=15, optim_params={"lr": 0.05}, valid_rate=None, verbose=False)
    for cls in DeepAnfisClassifier, DeepAnfisRegressor:
        yield cls(epochs=15, optim_params={"lr": 0.03}, valid_rate=None, verbose=False)
    for cls in KMeansAnfisClassifier, KMeansAnfisRegressor:
        yield cls(rule_counts=(2,), valid_rate=None)
    yield RlsAnfisClassifier()
    yield RlsAnfisRegressor()
    for cls in BioAnfisClassifier, BioAnfisRegressor:
        yield cls(reg_lambda=0.1, optim="OriginalGWO", optim_params={"epoch": 1, "pop_size": 5}, verbose=False)


if __name__ == "__main__":
    for estimator in estimators():
        print(f"Checking {estimator}", flush=True)
        check_estimator(estimator)
