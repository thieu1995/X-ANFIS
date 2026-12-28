"""Small input shapes, reversible preprocessing and parameter validation."""

import numpy as np
import pytest

from xanfis import Data, DataTransformer
from xanfis.helpers import validator
from xanfis.helpers.preprocessor import LabelEncoder, OneHotEncoder, TimeSeriesDifferencer, FeatureEngineering
from xanfis.helpers.scaler_util import ObjectiveScaler


@pytest.mark.parametrize("method", DataTransformer.SUPPORTED_SCALERS)
def test_scaler_round_trip_and_refit(method):
    X = np.random.default_rng(42).uniform(1, 3, (20, 2))
    transformed, scaler = Data.scale(X, scaling_methods=method)
    np.testing.assert_allclose(scaler.inverse_transform(transformed), X, atol=1e-8)
    np.testing.assert_allclose(scaler.fit(X + 1).transform(X), DataTransformer(method).fit(X + 1).transform(X))


def test_bad_scalers_and_shapes():
    with pytest.raises(ValueError):
        Data.scale([[1, 2]], "invalid")
    with pytest.raises(ValueError):
        Data.scale([[1, 2]], ("standard", "minmax"), [{}])
    with pytest.raises(TypeError):
        Data.scale(np.ones((2, 1, 2)))
    assert Data([[0]], [[1, 2]]).y.shape == (1, 2)
    assert Data.scale([[0, 1]])[0].shape == (1, 2)


@pytest.mark.parametrize("encoder", [LabelEncoder, OneHotEncoder])
def test_labels(encoder):
    instance = encoder()
    with pytest.raises(ValueError):
        instance.transform(["a"])
    encoded = instance.fit_transform(["a", "b", "a"])
    np.testing.assert_array_equal(instance.inverse_transform(encoded), ["a", "b", "a"])
    assert instance.fit(["a", "b"]).transform(["a"]).shape[0] == 1
    with pytest.raises(ValueError):
        instance.transform(["unseen"])


@pytest.mark.parametrize("objective", ["hinge", "sigmoid", "softmax", "self"])
def test_objective_scaler_handles_one_row(objective):
    scaler = ObjectiveScaler(objective, OneHotEncoder().fit([0, 1]))
    for target in ([0], [1], [1, 0, 0]):
        np.testing.assert_array_equal(scaler.inverse_transform(scaler.transform(target)), target)
    if objective == "hinge":
        np.testing.assert_array_equal(scaler.inverse_transform([-2, 2]), [0, 1])


def test_lag_and_threshold_features():
    X = np.arange(10).reshape(5, 2)
    differencer = TimeSeriesDifferencer(2)
    with pytest.raises(ValueError):
        differencer.inverse_difference(X)
    differences = differencer.difference(X)
    np.testing.assert_array_equal(differencer.inverse_difference(differences), X[2:])
    features = FeatureEngineering().create_threshold_binary_features(X, 4)
    np.testing.assert_array_equal(features[:, ::2], X)
    np.testing.assert_array_equal(features[:, 1::2], X < 4)


def test_open_and_closed_parameter_bounds():
    assert validator.check_int("seed", np.int64(0), [0, 10]) == 0
    assert validator.check_float("rate", 0.5, (0, 1)) == 0.5
    assert validator.check_bool("flag", True)
    assert validator.check_str("name", "a", ("a", "b")) == "a"
    assert validator.check_tuple_int("counts", (1, 2)) == (1, 2)
    assert validator.check_tuple_float("rates", (0.2, 0.3), [(0, 1), (0, 1)]) == (0.2, 0.3)
    for check, value, bounds in [
        (validator.check_int, 0.5, None), (validator.check_int, True, None),
        (validator.check_float, 0, (0, 1)), (validator.check_bool, 1, None),
        (validator.check_str, "x", ["a"]), (validator.check_tuple_int, [1, 2], [[0, 1]]),
        (validator.check_tuple_float, [0.2], None), (validator.check_float, 1, [1]),
    ]:
        with pytest.raises(ValueError):
            check("parameter", value, bounds)
