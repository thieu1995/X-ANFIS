"""Incremental ANFIS with fixed premises and recursive least squares."""

import numpy as np
import torch
from sklearn.base import ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_X_y

from xanfis.models.base_anfis import AnfisClassifierMixin, AnfisRegressorMixin, BaseAnfis, _labels, _seeded


class BaseRlsAnfis(BaseAnfis):
    """Update rule consequents one sample at a time without retaining past rows.

    The initial inverse information matrix is the identity divided by reg_lambda.
    With forgetting_factor=1 the recursion fits ridge regression on fixed rule
    features. A factor in (0, 1) gives more weight to recent observations.
    Memory for the inverse matrix is quadratic in num_rules * (n_features + 1).
    """

    valid_rate = None

    def __init__(self, num_rules=5, mf_class="Gaussian", vanishing_strategy="blend",
                 reg_lambda=1.0, forgetting_factor=1.0, seed=42):
        super().__init__(num_rules, mf_class, vanishing_strategy=vanishing_strategy,
                         reg_lambda=reg_lambda, seed=seed)
        self.forgetting_factor = forgetting_factor

    def fit(self, X, y):
        """Discard the previous stream and learn from rows in their supplied order."""
        self.__dict__.pop("is_fitted_", None)
        return self.partial_fit(X, y)

    def _initialize(self, X, y, classes):
        if self.reg_lambda is None or not np.isfinite(self.reg_lambda) or self.reg_lambda <= 0:
            raise ValueError("reg_lambda must be finite and positive for recursive least squares")
        self.device_ = "cpu"
        with _seeded(self.seed):
            train, _ = self._split(X, y, classes=classes)
            self.network = self._make_network().eval()
        width = self.num_rules * (self.size_input + 1)
        self.inverse_ = torch.eye(width, dtype=torch.float64) / self.reg_lambda
        self.weights_ = torch.zeros(width, self.size_output, dtype=torch.float64)
        self.n_samples_seen_ = 0
        self.loss_train = []
        return train

    def _next_batch(self, X, y, classes):
        X, y = check_X_y(X, y, dtype=np.float32, multi_output=True)
        if X.shape[1] != self.size_input:
            raise ValueError("The feature count changed during partial_fit")
        if isinstance(self, ClassifierMixin):
            if classes is not None and not np.array_equal(np.unique(classes), self.classes_):
                raise ValueError("The set of classes changed during partial_fit")
            y = LabelEncoder().fit(self.classes_).transform(_labels(y))
        elif y.reshape(len(X), -1).shape[1] != self.size_output:
            raise ValueError("The target count changed during partial_fit")
        return self._tensors(X, y)

    @torch.no_grad()
    def partial_fit(self, X, y, classes=None):
        """Update the model. Declare all classes on the first batch if any are missing."""
        if classes is not None and not isinstance(self, ClassifierMixin):
            raise ValueError("classes is only valid for classification")
        factor = self.forgetting_factor
        if not 0 < factor <= 1:
            raise ValueError("forgetting_factor must be in (0, 1]")
        if self.__sklearn_is_fitted__():
            X, y = self._next_batch(X, y, classes)
        else:
            X, y = self._initialize(X, y, classes)
        design, target = self.network._least_squares_data(X, y)
        for row, value in zip(design.double(), target.double()):
            projected = self.inverse_ @ row
            gain = projected / (factor + row @ projected)
            self.weights_.add_(torch.outer(gain, value - row @ self.weights_))
            self.inverse_.sub_(torch.outer(gain, projected)).div_(factor)
        if not torch.isfinite(self.weights_).all() or not torch.isfinite(self.inverse_).all():
            raise FloatingPointError("Unstable recursion. Reset with fit and increase forgetting_factor.")
        self.network.coeffs.copy_(self.weights_.reshape_as(self.network.coeffs))
        self.loss_train.append(self._criterion()(self.network(X), y).item())
        self.n_samples_seen_ += len(X)
        self.is_fitted_ = True
        return self


class RlsAnfisRegressor(AnfisRegressorMixin, BaseRlsAnfis):
    """Incrementally estimate one or more continuous targets."""


class RlsAnfisClassifier(AnfisClassifierMixin, BaseRlsAnfis):
    """Incrementally fit signed binary targets or one-hot multiclass targets."""
