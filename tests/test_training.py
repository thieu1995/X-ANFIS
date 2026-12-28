"""Regression tests for the shared estimator contract and training algorithms."""

from copy import deepcopy
import os

import numpy as np
import pytest
import torch
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline

from xanfis import (
    AnfisClassifier, AnfisRegressor, BioAnfisClassifier, BioAnfisRegressor, Data,
    DataTransformer, GdAnfisClassifier, GdAnfisRegressor, GaussianMembership,
)
from xanfis.helpers.metric_util import get_metric_sklearn
from xanfis.models.base_anfis import CustomANFIS, EarlyStopper


@pytest.fixture
def regression():
    X = np.random.default_rng(42).normal(size=(50, 3))
    return X, X[:, 0] ** 2 + X[:, 1]


def bio_options(mode="single"):
    return dict(optim="OriginalGWO", optim_params={"epoch": 2, "pop_size": 6}, mode=mode,
                n_workers=2 if mode in ("thread", "process") else None)


@pytest.mark.parametrize("model", [
    AnfisRegressor(epochs=3), GdAnfisRegressor(epochs=3),
    BioAnfisRegressor(**bio_options()), BioAnfisRegressor(**bio_options("swarm")),
    BioAnfisRegressor(**bio_options("thread")),
])
def test_repeat_fit_and_rng(model, regression):
    X, y = regression
    assert is_regressor(model)
    model = clone(model).set_params(num_rules=3, reg_lambda=0.01, verbose=False, valid_rate=0.2, seed=0)
    state = torch.get_rng_state()
    model.fit(X, y)
    first, history = model.predict(X), list(model.loss_train)
    assert torch.equal(torch.get_rng_state(), state)
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), first)
    np.testing.assert_allclose(model.loss_train, history)
    model.set_seed(7).fit(X, y)
    assert not np.allclose(model.predict(X), first)


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_parallel_matches_synchronous_swarm(regression, mode):
    if mode == "process" and (os.cpu_count() or 1) < 3:
        pytest.skip("MEALPY requires at least three CPUs for two process workers")
    X, y = regression

    def train(method):
        return BioAnfisRegressor(num_rules=2, seed=0, verbose=False, reg_lambda=0.1,
                                 **bio_options(method)).fit(X, y)

    swarm, parallel = train("swarm"), train(mode)
    assert parallel.optimizer.mode == mode
    assert parallel.mode_ == mode and parallel.n_workers_ == 2
    np.testing.assert_allclose(parallel.optimizer.g_best.solution, swarm.optimizer.g_best.solution)
    np.testing.assert_allclose(parallel.loss_train, swarm.loss_train)
    np.testing.assert_allclose(parallel.predict(X), swarm.predict(X))


def test_worker_limits(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    model = BioAnfisRegressor(mode="process")
    assert model._workers() == 2 and model.n_workers is None
    with pytest.raises(ValueError, match="n_workers"):
        model.set_params(n_workers=3)._workers()
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    with pytest.raises(ValueError, match="CPUs"):
        model.set_params(n_workers=None)._workers()
    assert model.set_params(mode="thread")._workers() == 4


@pytest.mark.parametrize("model", [
    AnfisClassifier(epochs=2), GdAnfisClassifier(epochs=2), BioAnfisClassifier(**bio_options()),
])
@pytest.mark.parametrize("count", [2, 3])
def test_labels_logits_and_probabilities(model, count):
    X, y = load_iris(return_X_y=True)
    X, y = X[y < count] / 5, np.array(["cat", "dog", "owl"])[y[y < count]]
    assert is_classifier(model)
    model = clone(model).set_params(num_rules=3, reg_lambda=0.01, verbose=False, valid_rate=0.2)
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), count)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(model.predict(X), model.classes_[proba.argmax(axis=1)])
    assert model.predict(X[:1]).shape == (1,)
    assert model.evaluate(y, model.predict(X), ["AS"])["AS"] == pytest.approx(model.score(X, y))
    results = model.evaluate(y, proba, {"CEL": {}, "ECE": {"n_bins": 5}, "BAS": {}, "APS": {}})
    assert results["CEL"] == pytest.approx(log_loss(y, proba), abs=1e-6)
    assert all(np.isfinite(list(results.values())))
    if count == 2 and isinstance(model, AnfisClassifier):
        assert model.score(X, y) > 0.9


def test_training_only_least_squares_and_validation(regression):
    X, y = regression
    model = AnfisRegressor(epochs=3, batch_size=13, seed=0, verbose=False, num_rules=2, reg_lambda=0.1)
    model.fit(X[:40], y[:40], validation_data=(X[40:], y[40:]))
    other = deepcopy(model.network)
    other.update_output_weights_by_least_squares(torch.Tensor(X[:40]), torch.Tensor(y[:40]))
    torch.testing.assert_close(other.coeffs, model.network.coeffs)
    assert min(model.loss_valid) == pytest.approx(mean_squared_error(y[40:], model.predict(X[40:])), rel=1e-5)
    assert model.best_epoch_ == np.argmin(model.loss_valid) + 1
    model.set_params(valid_rate=0).fit(X, y)
    assert not model.valid_mode and not model.loss_valid


def test_validation_and_test_partitions(regression):
    X, y = regression
    data = Data(X, y)
    train, test, y_train, _ = data.split_train_test(inplace=False)
    assert data.X_train is None
    model = GdAnfisRegressor(seed=0, valid_rate=0.25)
    loader, valid, _ = model.process_data(train, y_train)
    groups = [set(map(tuple, values)) for values in (test.astype("float32"), loader.dataset.tensors[0].numpy(), valid.numpy())]
    assert [len(g) for g in groups] == [10, 30, 10]
    assert len(set.union(*groups)) == len(X)


def test_patience_counts_plateaus_and_small_improvements():
    stopper = EarlyStopper(patience=2, epsilon=0.01)
    assert not stopper.early_stop(1)
    assert not stopper.early_stop(0.999)
    assert stopper.early_stop(1)


def test_bio_fitness_on_validation(regression):
    X, y = regression
    model = BioAnfisRegressor(num_rules=2, verbose=False, lb=np.array([-2]), ub=[2],
                              reg_lambda=0.1, **bio_options())
    model.fit(X[:40], y[:40], validation_data=(X[40:], y[40:]))
    assert model.loss_train[-1] == pytest.approx(mean_squared_error(y[40:], model.predict(X[40:])), rel=1e-5)
    assert "MSE" in model.evaluate(y, model.predict(X))


@pytest.mark.parametrize("options", [dict(lb=[1, 2], ub=[3, 4]), dict(lb=0, ub=-1), dict(obj_name="AS"),
                                     dict(optim="bad"), dict(mode="bad"), dict(n_workers=3), dict(seed=-1)])
def test_invalid_bio_configuration(regression, options):
    with pytest.raises(ValueError):
        BioAnfisRegressor(**options).fit(*regression)


def test_bio_probability_objective_and_cross_validation():
    X, y = load_iris(return_X_y=True)
    model = BioAnfisClassifier(num_rules=3, reg_lambda=0.1, obj_name="CEL", verbose=False, **bio_options())
    model.fit(X, y)
    assert model.loss_train[-1] == pytest.approx(log_loss(y, model.predict_proba(X)), abs=1e-6)
    pipeline = make_pipeline(DataTransformer("standard"), GdAnfisClassifier(epochs=2, verbose=False))
    scores = cross_validate(pipeline, X, y, scoring=get_metric_sklearn(metric_names=["BAS", "CEL"]),
                            cv=2, error_score="raise")
    assert np.all(scores["test_CEL"] < 0)
    assert np.all(scores["test_BAS"] >= 0)


@pytest.mark.parametrize("name", list(CustomANFIS.SUPPORT_MEMBERSHIP_CLASSES) + [GaussianMembership, GaussianMembership(3)])
def test_membership_strengths(name):
    model = CustomANFIS(3, 4, 1, mf_class=name, seed=1)
    X = torch.Tensor([[0, 0.1, 0.2], [30, 40, 100]])
    weights = model._get_membership_strengths(X)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    weights[:, 0].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.memberships.parameters())
    assert len(model.get_weights()) == model.get_weights_size()


@pytest.mark.parametrize("lmbda", [None, 0, 1.5, 2])
def test_scaling_round_trip(lmbda, regression):
    X, _ = regression
    transformer = DataTransformer(("standard", "yeo-johnson"), [{}, {"lmbda": lmbda}])
    scaled = clone(transformer).fit(X)
    np.testing.assert_allclose(scaled.inverse_transform(scaled.transform(X)), X, atol=1e-8)


def test_serialization_and_multioutput_export(regression, tmp_path):
    X, y = regression
    targets = np.column_stack((y, -y))
    model = GdAnfisRegressor(epochs=1, verbose=False).fit(X, targets)
    model.save_model(tmp_path)
    restored = model.load_model(tmp_path)
    np.testing.assert_allclose(restored.predict(X), model.predict(X))
    restored.save_y_predicted(X, targets, tmp_path)
    assert (tmp_path / "y_predicted.csv").read_text().startswith("y_true_0,y_true_1,y_pred_0,y_pred_1")
