from copy import deepcopy

import numpy as np
import pytest
import torch
from sklearn.base import clone

from xanfis import RlsAnfisClassifier, RlsAnfisRegressor


@pytest.mark.parametrize("outputs", [1, 2])
def test_recursive_solution_matches_batch_ridge(outputs, tmp_path):
    rng = np.random.default_rng(42)
    X, y = rng.normal(size=(40, 3)), rng.normal(size=(40, outputs))
    model = RlsAnfisRegressor(reg_lambda=0.1, seed=0).partial_fit(X[:10], y[:10])
    model.save_model(tmp_path)
    model = model.load_model(tmp_path).partial_fit(X[10:], y[10:])
    batch = deepcopy(model.network)
    batch.update_output_weights_by_least_squares(torch.Tensor(X), torch.Tensor(y))
    torch.testing.assert_close(batch.coeffs, model.network.coeffs)
    assert model.n_samples_seen_ == 40
    np.testing.assert_allclose(model.predict(X), clone(model).fit(X, y).predict(X), atol=1e-6)
    model.fit(X[:5], y[:5])
    assert model.n_samples_seen_ == 5


@pytest.mark.parametrize("labels", [["a", "b"], ["a", "b", "c"]])
def test_first_chunk_can_lack_classes(labels):
    X = np.arange(len(labels) * 6).reshape(-1, 1) / 10
    y = np.repeat(labels, 6)
    model = RlsAnfisClassifier().partial_fit(X[:5], y[:5], classes=labels)
    model.partial_fit(X[5:], y[5:])
    np.testing.assert_allclose(model.predict_proba(X), clone(model).fit(X, y).predict_proba(X), atol=1e-6)
    with pytest.raises(ValueError):
        model.partial_fit([[1]], ["unseen"])
    assert model.n_samples_seen_ == len(X)


def test_forgetting_prioritizes_recent_targets():
    X = np.zeros((20, 1))
    y = np.repeat([0, 1], 10)
    model = RlsAnfisRegressor(num_rules=1, forgetting_factor=0.8).fit(X, y)
    assert model.predict(X[:1]).item() > 0.85
    with pytest.raises(ValueError, match="feature"):
        model.partial_fit([[1, 2]], [1])


@pytest.mark.parametrize("options", [dict(reg_lambda=0), dict(forgetting_factor=1.1), dict(forgetting_factor=0)])
def test_invalid_recursion(options):
    with pytest.raises(ValueError):
        RlsAnfisRegressor(**options).fit([[1]], [1])
