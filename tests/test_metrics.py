"""Exercise PerMetrics 2.2 dispatch with actual model predictions."""

import numpy as np
import pytest
from mealpy import GWO
from sklearn.datasets import load_iris

from xanfis import BioAnfisRegressor, GdAnfisClassifier, GdAnfisRegressor
from xanfis.helpers.metric_util import PROBABILITY_METRICS, get_metric_sklearn


@pytest.mark.parametrize("classes", [2, 3])
def test_classification_objective_registry(classes):
    X, y = load_iris(return_X_y=True)
    X, y = X[y < classes] / 5, y[y < classes]
    model = GdAnfisClassifier(epochs=3, seed=7, verbose=False).fit(X, y)
    labels = model.predict(X)
    probabilities = model.predict_proba(X)
    for name in model.SUPPORTED_CLS_METRICS:
        pred = probabilities if name in PROBABILITY_METRICS else labels
        assert np.isfinite(model.evaluate(y, pred, [name])[name]), name
    one_hot = np.eye(classes)[y]
    assert model.evaluate(one_hot, probabilities, ["BAS"]) == model.evaluate(y, labels, ["BAS"])


def test_regression_objective_registry_and_scorer():
    X = np.random.default_rng(42).random((40, 3))
    y = X[:, 0] + X[:, 1] + 0.01
    model = GdAnfisRegressor(epochs=2, seed=0, verbose=False).fit(X, y)
    pred = model.predict(X)
    metrics = model.evaluate(y, pred, list(model.SUPPORTED_REG_METRICS))
    assert all(np.isfinite(value) for value in metrics.values())
    scorers = get_metric_sklearn("regression", ["RSE", "AR2", "MedAE", "MPL"])
    for name, scorer in scorers.items():
        sign = -1 if model.SUPPORTED_REG_METRICS[name] == "min" else 1
        assert scorer(model, X, y) == pytest.approx(sign * metrics[name])


def test_optimizer_instance_and_objective_isolation():
    optimizer = GWO.OriginalGWO(epoch=3, pop_size=6)
    params = {"name": "custom", "epoch": 1}
    X = np.random.default_rng(0).normal(size=(30, 2))
    model = BioAnfisRegressor(num_rules=2, optim=optimizer, optim_params=params,
                              obj_name="RSE", seed=0, verbose=False).fit(X, X[:, 0]**2)
    assert params == {"name": "custom", "epoch": 1}
    assert optimizer.epoch == 3 and optimizer.problem is None
    assert model.optimizer.name == "custom"
    before = model.predict(X)
    assert model.objective_function(model.optimizer.g_best.solution) == pytest.approx(model.fitness_history_[-1])
    model.objective_function(np.ones(model.network.get_weights_size()))
    np.testing.assert_array_equal(before, model.predict(X))
