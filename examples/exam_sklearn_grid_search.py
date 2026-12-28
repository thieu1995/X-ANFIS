"""Choose preprocessing and ANFIS parameters by CV, then evaluate once on held-out data."""

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from xanfis import AnfisClassifier, DataTransformer


def main():
    seed = 42
    X, y = load_iris(return_X_y=True, as_frame=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    pipeline = Pipeline([
        ("scale", DataTransformer()),
        ("model", AnfisClassifier(epochs=5, valid_rate=None, early_stopping=False, seed=seed, verbose=False)),
    ])
    grid = {
        "scale__scaling_methods": ["standard", "robust"],
        "model__num_rules": [2, 4],
        "model__reg_lambda": [0.01, 0.1],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = GridSearchCV(pipeline, grid, cv=cv, scoring=["accuracy", "neg_log_loss"],
                          refit="accuracy", n_jobs=1, error_score="raise")
    search.fit(X_dev, y_dev)
    print("Selected parameters", search.best_params_)
    print("Mean validation accuracy", search.best_score_)
    print("Test accuracy", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
