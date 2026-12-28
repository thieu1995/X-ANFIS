#!/usr/bin/env python
# Created by "Thieu" at 12:36, 17/09/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from scipy.stats import boxcox, yeojohnson
from scipy.special import boxcox as apply_boxcox, inv_boxcox, inv_boxcox1p
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from sklearn.utils.validation import check_array, check_is_fitted

from xanfis.helpers._validation import validate_data


class ObjectiveScaler:
    """
    For label scaler in classification (binary and multiple classification)
    """
    def __init__(self, obj_name="sigmoid", ohe_scaler=None):
        """
        ohe_scaler: Need to be an instance of One-Hot-Encoder for softmax scaler (multiple classification problem)
        """
        self.obj_name = obj_name
        self.ohe_scaler = ohe_scaler

    def transform(self, data):
        if self.obj_name == "sigmoid" or self.obj_name == "self":
            return data
        elif self.obj_name == "hinge":
            return np.where(np.asarray(data).reshape(-1) == 0, -1, 1)
        elif self.obj_name == "softmax":
            return self.ohe_scaler.transform(np.reshape(data, (-1, 1)))
        raise ValueError(f"Unknown objective: {self.obj_name}")

    def inverse_transform(self, data):
        if self.obj_name == "sigmoid":
            return (np.asarray(data).reshape(-1) > 0.5).astype(int)
        if self.obj_name == "hinge":
            return (np.asarray(data).reshape(-1) > 0).astype(int)
        if self.obj_name == "softmax":
            return np.argmax(np.atleast_2d(data), axis=1)
        if self.obj_name == "self":
            return data
        raise ValueError(f"Unknown objective: {self.obj_name}")


class Log1pScaler(TransformerMixin, BaseEstimator):

    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm to each element of the input data
        return np.log1p(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.expm1(X)


class LogeScaler(TransformerMixin, BaseEstimator):

    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm (base e) to each element of the input data
        return np.log(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.exp(X)


class SqrtScaler(TransformerMixin, BaseEstimator):

    def fit(self, X, y=None):
        # SqrtScaler doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the square root transformation to each element of the input data
        return np.sqrt(X)

    def inverse_transform(self, X):
        # Apply the square of each element to reverse the square root transformation
        return X ** 2


class BoxCoxScaler(TransformerMixin, BaseEstimator):

    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    def fit(self, X, y=None):
        self.lmbda_ = np.apply_along_axis(lambda col: boxcox(col)[1], 0, X) if self.lmbda is None else self.lmbda
        return self

    def transform(self, X):
        if np.any(np.asarray(X) <= 0):
            raise ValueError("Box-Cox requires strictly positive values")
        return apply_boxcox(X, self.lmbda_)

    def inverse_transform(self, X):
        return inv_boxcox(X, self.lmbda_)


class YeoJohnsonScaler(TransformerMixin, BaseEstimator):

    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    def fit(self, X, y=None):
        def estimate(col):
            return 1.0 if np.ptp(col) == 0 else yeojohnson(col)[1]

        self.lmbda_ = np.apply_along_axis(estimate, 0, X) if self.lmbda is None else self.lmbda
        return self

    def transform(self, X):
        if np.ndim(self.lmbda_) == 0:
            return yeojohnson(np.ravel(X), lmbda=float(self.lmbda_)).reshape(np.shape(X))
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.lmbda_):
            raise ValueError("Expected the same features used during fit")
        return np.column_stack([yeojohnson(col, lmbda=power) for col, power in zip(X.T, self.lmbda_)])

    def inverse_transform(self, X):
        X = np.asarray(X, dtype=float)
        result = np.empty_like(X)
        positive = X >= 0
        powers = np.broadcast_to(self.lmbda_, X.shape)
        result[positive] = inv_boxcox1p(X[positive], powers[positive])
        result[~positive] = -inv_boxcox1p(-X[~positive], 2 - powers[~positive])
        return result


class SinhArcSinhScaler(TransformerMixin, BaseEstimator):
    # https://stats.stackexchange.com/questions/43482/transformation-to-increase-kurtosis-and-skewness-of-normal-r-v
    def __init__(self, epsilon=0.1, delta=1.0):
        self.epsilon = epsilon
        self.delta = delta

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.sinh(self.delta * np.arcsinh(X) - self.epsilon)

    def inverse_transform(self, X):
        return np.sinh((np.arcsinh(X) + self.epsilon) / self.delta)


class DataTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Fit a sequence of reversible feature-wise transformations on training data."""

    SUPPORTED_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "max-abs": MaxAbsScaler,
                         "log1p": Log1pScaler, "loge": LogeScaler, "sqrt": SqrtScaler,
                         "sinh-arc-sinh": SinhArcSinhScaler, "robust": RobustScaler,
                         "box-cox": BoxCoxScaler, "yeo-johnson": YeoJohnsonScaler}

    def __init__(self, scaling_methods=('standard', ), list_dict_paras=None):
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    @property
    def scalers(self):
        return self.scalers_

    def __setstate__(self, state):
        if "scalers" in state:
            state["scalers_"] = state.pop("scalers")
        super().__setstate__(state)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "scalers_")

    def fit(self, X, y=None):
        self.__dict__.pop("scalers_", None)
        # A step with copy=False must not change the data before fit_transform calls transform.
        X = validate_data(self, X, dtype="numeric", reset=True, copy=True)
        methods = [self.scaling_methods] if isinstance(self.scaling_methods, str) else self.scaling_methods
        options = self.list_dict_paras
        if options is None:
            options = [{} for _ in methods]
        elif isinstance(options, dict):
            options = [options]
        if not len(methods) or len(options) != len(methods):
            raise ValueError("Provide one parameter dictionary per scaling method")
        scalers = []
        for method, params in zip(methods, options):
            if method not in self.SUPPORTED_SCALERS:
                raise ValueError(f"Unknown scaling method: {method}")
            scaler = self.SUPPORTED_SCALERS[method](**params)
            X = check_array(scaler.fit_transform(X))
            scalers.append(scaler)
        self.scalers_ = scalers
        return self

    def transform(self, X):
        check_is_fitted(self, "scalers_")
        X = validate_data(self, X, dtype="numeric", reset=False)
        for scaler in self.scalers_:
            X = check_array(scaler.transform(X))
        return X

    def inverse_transform(self, X):
        check_is_fitted(self, "scalers_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        for scaler in reversed(self.scalers_):
            X = scaler.inverse_transform(X)
        return X
