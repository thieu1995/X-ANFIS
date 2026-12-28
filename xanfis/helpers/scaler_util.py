#!/usr/bin/env python
# Created by "Thieu" at 12:36, 17/09/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from scipy.stats import boxcox, yeojohnson
from scipy.special import inv_boxcox, inv_boxcox1p
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler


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
            data = np.squeeze(np.array(data))
            data[np.where(data == 0)] = -1
            return data
        elif self.obj_name == "softmax":
            data = self.ohe_scaler.transform(np.reshape(data, (-1, 1)))
            return data

    def inverse_transform(self, data):
        if self.obj_name == "sigmoid":
            data = np.squeeze(np.array(data))
            data = np.rint(data).astype(int)
        elif self.obj_name == "hinge":
            data = np.squeeze(np.array(data))
            data = np.ceil(data).astype(int)
            data[np.where(data == -1)] = 0
        elif self.obj_name == "softmax":
            data = np.squeeze(np.array(data))
            data = np.argmax(data, axis=1)
        return data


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
        self.lmbda_ = boxcox(np.ravel(X))[1] if self.lmbda is None else self.lmbda
        return self

    def transform(self, X):
        return boxcox(np.ravel(X), lmbda=self.lmbda_).reshape(np.shape(X))

    def inverse_transform(self, X):
        return inv_boxcox(X, self.lmbda_)


class YeoJohnsonScaler(TransformerMixin, BaseEstimator):

    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    def fit(self, X, y=None):
        self.lmbda_ = yeojohnson(np.ravel(X))[1] if self.lmbda is None else self.lmbda
        return self

    def transform(self, X):
        return yeojohnson(np.ravel(X), lmbda=self.lmbda_).reshape(np.shape(X))

    def inverse_transform(self, X):
        X = np.asarray(X, dtype=float)
        result = np.empty_like(X)
        positive = X >= 0
        result[positive] = inv_boxcox1p(X[positive], self.lmbda_)
        result[~positive] = -inv_boxcox1p(-X[~positive], 2 - self.lmbda_)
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


class DataTransformer(TransformerMixin, BaseEstimator):

    SUPPORTED_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "max-abs": MaxAbsScaler,
                         "log1p": Log1pScaler, "loge": LogeScaler, "sqrt": SqrtScaler,
                         "sinh-arc-sinh": SinhArcSinhScaler, "robust": RobustScaler,
                         "box-cox": BoxCoxScaler, "yeo-johnson": YeoJohnsonScaler}

    def __init__(self, scaling_methods=('standard', ), list_dict_paras=None):
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    def fit(self, X, y=None):
        methods = [self.scaling_methods] if isinstance(self.scaling_methods, str) else self.scaling_methods
        options = self.list_dict_paras
        if options is None:
            options = [{} for _ in methods]
        elif isinstance(options, dict):
            options = [options]
        if not len(methods) or len(options) != len(methods):
            raise ValueError("Provide one parameter dictionary per scaling method")
        self.scalers = []
        for method, params in zip(methods, options):
            if method not in self.SUPPORTED_SCALERS:
                raise ValueError(f"Unknown scaling method: {method}")
            scaler = self.SUPPORTED_SCALERS[method](**params)
            X = scaler.fit_transform(X)
            self.scalers.append(scaler)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        for scaler in self.scalers:
            X = scaler.transform(X)
        return X

    def inverse_transform(self, X):
        for scaler in reversed(self.scalers):
            X = scaler.inverse_transform(X)
        return X
