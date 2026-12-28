import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import make_moons

from xanfis import DeepAnfisClassifier, DeepAnfisRegressor
from xanfis.models.base_anfis import CustomANFIS


def test_deep_layers_train_end_to_end():
    X, y = make_moons(n_samples=80, noise=0.1, random_state=10)
    model = DeepAnfisClassifier(hidden_dims=(4, 4), num_rules=3, epochs=4, batch_size=16,
                                valid_rate=0.2, verbose=False, seed=0)
    model.fit(X, y)
    assert [layer.output_dim for layer in model.network] == [4, 4, 1]
    for layer in model.network:
        assert isinstance(layer, CustomANFIS)
        for parameter in [layer.coeffs, layer.memberships[0].centers]:
            assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
    probas = model.predict_proba(X)
    assert probas.shape == (80, 2)
    np.testing.assert_allclose(probas, clone(model).fit(X, y).predict_proba(X))
    np.testing.assert_allclose(probas.sum(axis=1), 1, atol=1e-6)


def test_deep_multioutput_learns_and_round_trips(tmp_path):
    X = np.linspace(-1, 1, 64).reshape(-1, 1)
    y = np.column_stack((X, X**2))
    model = DeepAnfisRegressor(hidden_dims=(4,), num_rules=3, epochs=20, optim_params={"lr": 0.02},
                               valid_rate=None, early_stopping=False, verbose=False)
    model.fit(X, y)
    assert model.loss_train[-1] < model.loss_train[0]
    assert model.predict(X).shape == y.shape
    model.save_model(tmp_path)
    np.testing.assert_allclose(model.load_model(tmp_path).predict(X), model.predict(X))


@pytest.mark.parametrize("dims", [(), 4, (4, 0), (1.5,)])
def test_invalid_widths(dims):
    X, y = make_moons(random_state=0)
    with pytest.raises(ValueError, match="hidden_dims"):
        DeepAnfisClassifier(hidden_dims=dims).fit(X, y)
