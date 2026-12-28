"""Scale features on training rows only, then use an explicit validation set for stopping."""

from inspect import signature

from sklearn import config_context
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline

from xanfis import Data, DataTransformer, GdAnfisClassifier


def main():
    X, y = load_iris(return_X_y=True, as_frame=True)
    data = Data(X, y).split_train_valid_test(valid_size=0.2, test_size=0.2, stratify=y, random_state=42)
    model = GdAnfisClassifier(epochs=30, n_patience=4, optim_params={"lr": 0.01}, seed=42, verbose=False)
    scale = DataTransformer("standard")
    y_train, y_val, y_test = data.y_train.ravel(), data.y_valid.ravel(), data.y_test.ravel()

    if "transform_input" in signature(Pipeline).parameters:
        with config_context(enable_metadata_routing=True):
            model.set_fit_request(X_val=True, y_val=True)
            pipe = Pipeline([("scale", scale), ("model", model)], transform_input=["X_val"])
            pipe.fit(data.X_train, y_train, X_val=data.X_valid, y_val=y_val)
            score = pipe.score(data.X_test, y_test)
    else:
        # scikit-learn 1.2–1.5
        X_train = scale.fit_transform(data.X_train)
        model.fit(X_train, y_train, validation_data=(scale.transform(data.X_valid), y_val))
        score = model.score(scale.transform(data.X_test), y_test)
    print("Training and validation rows", model.n_train_samples_, model.n_validation_samples_)
    print("Best epoch", model.best_epoch_)
    print("Test accuracy", score)


if __name__ == "__main__":
    main()
