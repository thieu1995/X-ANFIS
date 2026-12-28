"""Regression coverage for issue #1, issue #2 and the method rename in PR #3."""

import numpy as np
import pytest
import torch

from xanfis import AnfisClassifier, GdAnfisClassifier, GdAnfisRegressor


class LegacyStrength:
    """Recreate the bound-method lookup emitted by the 1.1 pickle protocol."""

    def __init__(self, network):
        self.network = network

    def __reduce__(self):
        return getattr, (self.network, "__get_strength_by_" + self.network.vanishing_strategy)


@pytest.mark.parametrize("strategy", ["prod", "mean", "blend"])
@pytest.mark.parametrize("estimator,classes", [(GdAnfisRegressor, 0), (AnfisClassifier, 2), (GdAnfisClassifier, 3)])
def test_load_legacy_model(tmp_path, strategy, estimator, classes):
    X = np.random.default_rng(42).normal(size=(30, 2)).astype("float32")
    y = np.arange(len(X)) % classes if classes else X[:, 0]
    model = estimator(epochs=1, num_rules=3, valid_rate=None, verbose=False, vanishing_strategy=strategy).fit(X, y)
    network = model.network
    if classes:
        network.act_output_ = torch.nn.Sigmoid() if classes == 2 else torch.nn.Softmax(dim=1)
    for attr in ("is_fitted_", "device_", "n_features_in_"):
        delattr(model, attr)
    if not classes:
        del model.target_ndim_  # Legacy regressors always returned a matrix.
    network._get_strength = LegacyStrength(network)
    with torch.no_grad():
        network.memberships[0].widths.fill_(-0.2)
        inputs = torch.from_numpy(X)
        values = torch.stack([torch.exp(-(inputs - m.centers)**2 / (2 * m.widths.clamp_min(1e-8)**2))
                              for m in network.memberships], dim=1)
        product, mean = values.prod(2), values.mean(2)
        alpha = torch.sigmoid(-10 * ((product + 1e-8).log() + 6))
        weights = {"prod": product, "mean": mean, "blend": (1 - alpha) * product + alpha * mean}[strategy]
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
        output = torch.einsum("ni,rij->nrj", inputs, network.coeffs[:, :-1]) + network.coeffs[:, -1]
        expected = network.act_output_((weights.unsqueeze(-1) * output).sum(1)).numpy()

    model.save_model(save_path=tmp_path, filename="old.pkl")
    restored = estimator.load_model(load_path=tmp_path, filename="old.pkl")
    if classes == 2:
        expected = np.column_stack((1 - expected, expected))
    for _ in range(2):
        assert not hasattr(restored.network, "_get_strength")
        if classes:
            np.testing.assert_allclose(restored.predict_proba(X), expected, atol=1e-6)
            np.testing.assert_array_equal(restored.predict(X), expected.argmax(axis=1))
        else:
            np.testing.assert_allclose(restored.predict(X), expected, atol=1e-6)
        path = tmp_path / "nested" / "converted.pkl"
        restored.save_model(path)
        restored = estimator.load_model(path)


@pytest.mark.parametrize("strategy", ["prod", "mean", "blend"])
def test_new_files_store_strategy_names(tmp_path, strategy):
    X = np.arange(30, dtype="float32").reshape(15, 2) / 30
    model = GdAnfisRegressor(epochs=1, verbose=False, vanishing_strategy=strategy).fit(X, X[:, 0])
    model.save_model(tmp_path, filename="model")
    assert b"__get_strength_by_" not in (tmp_path / "model.pkl").read_bytes()
    restored = GdAnfisRegressor.load_model(tmp_path / "model.pkl")
    assert not hasattr(restored.network, "_legacy_normalization")
    np.testing.assert_allclose(restored.predict(X), model.predict(X))
