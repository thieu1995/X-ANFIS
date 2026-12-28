"""Choose sequential or parallel fitness evaluation with the same seeded data split."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xanfis import BioAnfisClassifier


def main(mode="single", n_workers=None):
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = BioAnfisClassifier(
        optim="OriginalGWO", optim_params={"epoch": 3, "pop_size": 8},
        num_rules=3, reg_lambda=0.1, obj_name="CEL", mode=mode, n_workers=n_workers,
        seed=42, verbose=False,
    )
    pipe = make_pipeline(StandardScaler(), model).fit(X_train, y_train)
    print("MEALPY mode and workers", model.mode_, model.n_workers_)
    print("Best cross-entropy", model.fitness_history_[-1])
    print("Test accuracy", pipe.score(X_test, y_test))


if __name__ == "__main__":
    main("swarm")
    main("thread", n_workers=2)
    # On a machine with at least three CPUs, also try main("process", n_workers=2).
