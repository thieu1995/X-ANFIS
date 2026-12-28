import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_iris

from xanfis import KMeansAnfisClassifier, KMeansAnfisRegressor


def test_select_structure_on_validation_only():
    X = np.linspace(-1, 1, 80).reshape(-1, 1)
    y = np.column_stack((X**2, np.abs(X)))
    model = KMeansAnfisRegressor(rule_counts=(4, 1, 2), seed=0)
    model.fit(X[::2], y[::2], validation_data=(X[1::2], y[1::2]))
    losses = model.validation_losses_
    assert model.num_rules_ == min(losses, key=losses.get)
    assert model.num_rules_ > 1
    assert len(model.network.memberships) == model.num_rules_
    for count, loss in losses.items():
        fixed = KMeansAnfisRegressor(rule_counts=(count,), seed=0, valid_rate=None)
        fixed.fit(X[::2], y[::2])
        assert loss == pytest.approx(np.mean((fixed.predict(X[1::2]) - y[1::2])**2), rel=1e-4)


def test_kmeans_binary_and_multiclass():
    X, y = load_iris(return_X_y=True)
    for count in (2, 3):
        data, labels = X[y < count], y[y < count] + 10
        model = KMeansAnfisClassifier(seed=0).fit(data, labels)
        assert model.predict_proba(data).shape == (len(data), count)
        assert model.score(data, labels) > 0.85
        second = clone(model).fit(data, labels)
        assert model.validation_losses_ == pytest.approx(second.validation_losses_)
        np.testing.assert_array_equal(model.predict(data), second.predict(data))


def test_width_floor_and_no_leakage():
    model = KMeansAnfisRegressor(rule_counts=(1,))
    X = np.array([[0, 0], [1, 0], [2, 0]])
    model.fit(X, np.arange(3), validation_data=([[1000, 0]], [10]))
    membership = model.network.memberships[0]
    torch.testing.assert_close(membership.centers, torch.Tensor([1, 0]))
    assert (membership.widths > 0).all()


@pytest.mark.parametrize("options", [dict(rule_counts=()), dict(rule_counts=(0,)), dict(rule_counts=(200,)),
                                     dict(width_floor=0), dict(valid_rate=None)])
def test_bad_structure_options(options):
    with pytest.raises(ValueError):
        KMeansAnfisClassifier(**options).fit(*load_iris(return_X_y=True))
