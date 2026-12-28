"""Select a Deep or Bio ANFIS classifier on Iris with nested stratified CV."""

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xanfis import BioAnfisClassifier, DeepAnfisClassifier


def main():
    seed = 42
    X, y = load_iris(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    deep = DeepAnfisClassifier(num_rules=3, epochs=15, optim_params={"lr": 0.02},
                               valid_rate=None, early_stopping=False, seed=seed, verbose=False)
    bio = BioAnfisClassifier(optim="OriginalGWO", optim_params={"epoch": 2, "pop_size": 6},
                             obj_name="CEL", mode="swarm", reg_lambda=0.1, seed=seed, verbose=False)
    pipe = Pipeline([("scale", StandardScaler()), ("model", deep)])
    # Each candidate replaces the final step and tunes only its own parameters.
    grid = [
        {"model": [deep], "model__hidden_dims": [(4,), (6, 3)]},
        {"model": [bio], "model__num_rules": [2, 4]},
    ]
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy", n_jobs=1, error_score="raise")

    # Each outer training fold runs a fresh search without seeing its evaluation rows.
    outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 1)
    scores = cross_validate(search, X_dev, y_dev, cv=outer, scoring=["accuracy", "neg_log_loss"],
                            n_jobs=1, error_score="raise")
    print("Nested CV accuracy", scores["test_accuracy"].mean())
    print("Nested CV log loss", -scores["test_neg_log_loss"].mean())

    search.fit(X_dev, y_dev)
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        settings = {key: value for key, value in params.items() if key != "model"}
        print(type(params["model"]).__name__, settings, "inner CV accuracy", score)
    print("Selected classifier", search.best_params_)
    print("Test accuracy", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
