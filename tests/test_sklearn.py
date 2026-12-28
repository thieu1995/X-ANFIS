"""Public scikit-learn workflows, from typed data to out-of-fold predictions."""

from inspect import signature
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.base import clone, is_classifier
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xanfis import (
    AnfisClassifier, AnfisRegressor, BioAnfisClassifier, BioAnfisRegressor, Data, DataTransformer,
    DeepAnfisClassifier, DeepAnfisRegressor, GdAnfisClassifier, GdAnfisRegressor, KMeansAnfisClassifier,
    KMeansAnfisRegressor, RlsAnfisClassifier, RlsAnfisRegressor,
)


@pytest.fixture
def frame():
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(48, 3)), columns=["a", "b", "c"])
    return X, 2 * X.a - X.b


def estimators():
    for cls in (AnfisClassifier, AnfisRegressor, GdAnfisClassifier, GdAnfisRegressor,
                DeepAnfisClassifier, DeepAnfisRegressor):
        yield cls(epochs=2, valid_rate=None, verbose=False, reg_lambda=0.1)
    for cls in (BioAnfisClassifier, BioAnfisRegressor):
        yield cls(optim="OriginalGWO", optim_params={"epoch": 1, "pop_size": 5}, reg_lambda=0.1, verbose=False)
    for cls in (KMeansAnfisClassifier, KMeansAnfisRegressor):
        yield cls(rule_counts=(2,), valid_rate=None)
    yield RlsAnfisClassifier()
    yield RlsAnfisRegressor()


@pytest.mark.parametrize("model", list(estimators()), ids=lambda m: type(m).__name__)
def test_grid_pipeline_and_out_of_fold_predictions(frame, model):
    X, y = frame
    classifier = is_classifier(model)
    y = np.where(y > 0, "yes", "no") if classifier else y
    cv = (StratifiedKFold if classifier else KFold)(2, shuffle=True, random_state=0)
    pipe = Pipeline([("scale", DataTransformer()), ("anfis", model.set_seed(0))])
    grid = {"anfis__rule_counts": [(1,), (2,)]} if "rule_counts" in model.get_params() else {"anfis__num_rules": [1, 2]}
    score = "neg_log_loss" if classifier else "neg_mean_squared_error"
    search = GridSearchCV(pipe, grid, scoring=score, cv=cv, error_score="raise").fit(X, y)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    assert not model.__sklearn_is_fitted__()
    assert search.best_estimator_["anfis"].n_train_samples_ == len(X)
    assert search.predict(X).shape == y.shape
    method = "predict_proba" if classifier else "predict"
    pred = cross_val_predict(search.best_estimator_, X, y, method=method, cv=cv)
    if classifier:
        assert pred.shape == (len(y), 2)
        np.testing.assert_allclose(pred.sum(axis=1), 1, atol=1e-6)
    else:
        assert pred.shape == y.shape
    assert np.isfinite(pred).all()


def test_training_only_transform_and_parallel_cv(frame):
    X, y = frame
    pipe = make_pipeline(DataTransformer(), RlsAnfisRegressor(num_rules=2, seed=0))
    model = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    cv = KFold(3, shuffle=True, random_state=0)
    opts = dict(cv=cv, scoring="neg_mean_squared_error", error_score="raise", return_estimator=True)
    results = cross_validate(model, X, y, n_jobs=2, **opts)
    np.testing.assert_allclose(results["test_score"], cross_validate(model, X, y, n_jobs=1, **opts)["test_score"])
    for fitted, (train, test) in zip(results["estimator"], cv.split(X)):
        np.testing.assert_allclose(fitted.regressor_[0].scalers_[0].mean_, X.iloc[train].mean())
        np.testing.assert_allclose(fitted.transformer_.mean_, [y.iloc[train].mean()])
        assert fitted.predict(X.iloc[test]).shape == (len(test),)


def test_typed_columns_and_target_shapes(frame):
    X, y = frame
    X["kind"] = np.where(X.a > 0, "red", "blue")
    X.loc[0, "b"] = np.nan
    columns = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(), DataTransformer("robust")), ["a", "b", "c"]),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["kind"]),
    ], sparse_threshold=0)
    pipe = make_pipeline(columns, AnfisRegressor(epochs=1, verbose=False, valid_rate=None))
    for target in (y, y.to_frame(), pd.concat([y, -y], axis=1)):
        pipe.fit(X, target)
        assert pipe.predict(X.assign(kind="unknown")).shape == target.shape


@pytest.mark.skipif("transform_input" not in signature(Pipeline).parameters, reason="Requires scikit-learn >= 1.6")
def test_pipeline_transforms_validation_features_only(frame):
    X, y = frame
    with config_context(enable_metadata_routing=True):
        model = GdAnfisRegressor(epochs=2, verbose=False, seed=0).set_fit_request(X_val=True, y_val=True)
        pipe = Pipeline([("scale", DataTransformer()), ("anfis", model)], transform_input=["X_val"])
        pipe.fit(X[:36], y[:36], X_val=X[36:], y_val=y[36:])
        assert model.n_train_samples_ == 36 and model.n_validation_samples_ == 12
        np.testing.assert_allclose(pipe[0].scalers_[0].mean_, X[:36].mean())
        expected = np.mean((pipe.predict(X[36:]) - y[36:])**2)
        assert expected == pytest.approx(min(model.loss_valid_), rel=1e-5)


@pytest.mark.parametrize("model", [
    GdAnfisRegressor(epochs=2, verbose=False), KMeansAnfisRegressor(),
    BioAnfisRegressor(optim="OriginalGWO", optim_params={"epoch": 1, "pop_size": 5}, verbose=False),
])
def test_explicit_validation_and_column_names(frame, model):
    X, y = frame
    bad = X.iloc[:, ::-1]
    model.fit(X[:36], y[:36], X_val=X[36:], y_val=y[36:])
    np.testing.assert_array_equal(model.feature_names_in_, X.columns)
    assert model.n_train_samples_ == 36 and model.n_validation_samples_ == 12
    ref = clone(model).fit(X[:36], y[:36], validation_data=(X[36:], y[36:]))
    np.testing.assert_allclose(model.predict(X), ref.predict(X))
    with pytest.raises(ValueError, match="feature names"):
        model.predict(bad)
    with pytest.raises(ValueError, match="feature names"):
        model.fit(X[:36], y[:36], validation_data=(bad[36:], y[36:]))
    with pytest.raises(ValueError, match="X_val"):
        model.fit(X, y, X_val=X)
    with pytest.raises(ValueError, match="validation_data"):
        model.fit(X, y, (X, y), X_val=X, y_val=y)


def test_transformer_schema_and_partial_fit(frame):
    X, y = frame
    transformer = DataTransformer(("standard", "minmax")).set_output(transform="pandas")
    with pytest.raises(NotFittedError):
        transformer.transform(X)
    data = transformer.fit_transform(X)
    assert data.columns.equals(X.columns)
    np.testing.assert_allclose(transformer.inverse_transform(data), X, atol=1e-7)
    stream = RlsAnfisRegressor().partial_fit(data[:10], y[:10])
    with pytest.raises(ValueError, match="feature names"):
        stream.partial_fit(data.iloc[10:, ::-1], y[10:])
    assert stream.n_samples_seen_ == 10
    with pytest.raises(ValueError, match="feature names"):
        transformer.transform(X.iloc[:, ::-1])
    with pytest.raises(ValueError):
        transformer.transform(X.assign(a=np.inf))
    with pytest.raises(ValueError):
        stream.partial_fit(data, np.full(len(data), np.nan))


def test_data_partition_sizes_and_order(frame):
    X, y = frame
    labels = np.arange(len(X)) % 3
    data = Data(X, labels)
    splits = data.split_train_valid_test(valid_size=0.25, test_size=0.25, stratify=labels, random_state=0, inplace=False)
    assert data.X_valid is None
    data.split_train_valid_test(valid_size=0.25, test_size=0.25, stratify=labels, random_state=0)
    assert data.X_valid.equals(splits[1])
    assert len(set.union(*(set(part.index) for part in splits[:3]))) == len(X)
    for part, size in zip(splits[3:], (24, 12, 12)):
        np.testing.assert_array_equal(np.bincount(part.ravel()), [size // 3] * 3)
    data.split_train_valid_test(shuffle=False)
    assert data.X_train.equals(X[:28]) and data.X_valid.equals(X[28:38]) and data.X_test.equals(X[38:])
    data.split_train_test()
    assert data.X_valid is None and data.y_valid is None
    with pytest.raises(ValueError):
        data.split_train_valid_test(valid_size=0.6, test_size=0.5)


def test_legacy_attributes_and_prediction_shapes(frame):
    X, y = frame
    model = GdAnfisRegressor(epochs=1, verbose=False).fit(X, y)
    state = vars(model).copy()
    del state["target_ndim_"]
    for name in ("network", "loss_train", "task", "size_input", "size_output"):
        state[name] = state.pop(name + "_")
    restored = type(model).__new__(type(model))
    restored.__setstate__(state)
    restored = pickle.loads(pickle.dumps(restored))
    assert restored.network is restored.network_
    assert restored.predict(X).shape == (len(X), 1)
    np.testing.assert_allclose(restored.predict(X).ravel(), model.predict(X))


@pytest.mark.parametrize("method", ["box-cox", "yeo-johnson"])
def test_independent_power_transforms(frame, method):
    X, _ = frame
    X = np.exp(X)
    combined = DataTransformer(method).fit_transform(X)
    separate = np.hstack([DataTransformer(method).fit_transform(X[[name]]) for name in X.columns])
    np.testing.assert_allclose(combined, separate, rtol=1e-5, atol=1e-6)


def test_scaler_copy_false_and_reversed_targets(frame):
    X, y = frame
    raw = X.to_numpy(copy=True)
    scaled = DataTransformer("standard", {"copy": False}).fit_transform(raw)
    np.testing.assert_allclose(scaled, StandardScaler().fit_transform(X))
    m = RlsAnfisRegressor(seed=0).fit(X[::-1], y.to_numpy()[::-1])
    assert np.isfinite(m.predict(X)).all()


def test_seeded_threaded_search_matches_sequential(frame):
    from joblib import parallel_backend

    X, y = frame
    pipe = make_pipeline(DataTransformer(), GdAnfisRegressor(epochs=3, seed=0, verbose=False))
    grid = {"gdanfisregressor__num_rules": [2, 4], "datatransformer__scaling_methods": ["standard", "robust"]}
    search = GridSearchCV(pipe, grid, cv=2, n_jobs=1, scoring="neg_mean_squared_error", error_score="raise")
    reference = search.fit(X, y).cv_results_["mean_test_score"]
    with parallel_backend("threading"):
        result = clone(search).set_params(n_jobs=2).fit(X, y)
    np.testing.assert_allclose(result.cv_results_["mean_test_score"], reference)


def test_bio_search_over_optimizer_settings(frame):
    X, y = frame
    pipe = Pipeline([("scale", StandardScaler()), ("anfis", BioAnfisRegressor(
        num_rules=2, optim="OriginalGWO", reg_lambda=0.1, seed=0, verbose=False))])
    grid = {"anfis__mode": ["single", "swarm"], "anfis__optim_params": [{"epoch": 1, "pop_size": 5}]}
    search = GridSearchCV(pipe, grid, cv=2, n_jobs=2, error_score="raise").fit(X, y)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    assert search.best_estimator_["anfis"].mode_ == search.best_params_["anfis__mode"]
    assert search.best_estimator_["anfis"].n_workers_ is None
