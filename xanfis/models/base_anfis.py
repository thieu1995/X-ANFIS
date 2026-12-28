#!/usr/bin/env python
# Created by "Thieu" at 21:01, 10/04/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Shared PyTorch network, data preparation and training strategies."""

from contextlib import contextmanager
from copy import deepcopy
from numbers import Integral
import os
from pathlib import Path
import pickle
from threading import RLock
from typing import TypeVar

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from mealpy import FloatVar, Optimizer, get_all_optimizers
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, column_or_1d

from xanfis.helpers import membership_family as mfam
from xanfis.helpers._validation import validate_data
from xanfis.helpers.metric_util import (
    get_all_classification_metrics, get_all_regression_metrics, get_metrics, PROBABILITY_METRICS,
)

EstimatorType = TypeVar("EstimatorType", bound="BaseAnfis")
_TORCH_RNG_LOCK = RLock()


@contextmanager
def _seeded(seed, device="cpu"):
    """Keep seeded initialization and training local to this fit."""
    if seed is None:
        yield
        return
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be None or an integer between 0 and 2**32 - 1")
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    # fork_rng saves process-wide state. Concurrent seeded fits must not interleave.
    with _TORCH_RNG_LOCK, torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(int(seed))
        if devices:
            torch.cuda.manual_seed(int(seed))
        yield


class EarlyStopper:
    """Stop after patience epochs without a loss decrease larger than epsilon."""

    def __init__(self, patience=1, epsilon=0.01):
        if not isinstance(patience, Integral) or patience < 1 or epsilon < 0:
            raise ValueError("patience must be positive and epsilon non-negative")
        self.patience = patience
        self.epsilon = epsilon
        self.counter = 0
        self.min_loss = float("inf")

    def early_stop(self, loss):
        if loss < self.min_loss - self.epsilon:
            self.min_loss = loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class CustomANFIS(nn.Module):
    """
    A customizable Adaptive Neuro-Fuzzy Inference System (ANFIS) model implemented in PyTorch.

    This class implements a modular and flexible ANFIS architecture that supports different membership functions,
    activation functions, task types (classification, binary classification, regression), and rule strengths
    calculation strategies (to address vanishing gradient issues in fuzzy logic models).

    Parameters:
        input_dim (int): Number of input features.
        num_rules (int): Number of fuzzy rules in the ANFIS model.
        output_dim (int): Number of output units (e.g., number of classes for classification tasks).
        mf_class (str or mfam.BaseMembership, optional): The membership function class to use. Can be a string
            referring to a predefined membership function name or an instance of a custom membership class.
        task (str, optional): Type of learning task: 'classification', 'binary_classification', or 'regression'.
            Default is 'classification'.
        act_output (str, optional): Activation function to apply at the output layer. If not provided, a default
            activation is chosen based on the task (Softmax for classification, Sigmoid for binary classification,
            Identity for regression).
        vanishing_strategy (str, optional): Strategy for computing rule strength to mitigate vanishing gradient
            issues. Supported values: 'prod', 'mean', 'blend'. Default is 'prod'.
        reg_lambda (float, optional): Regularization strength for L2-regularized least squares when updating
            consequent parameters. Default is 0 (no regularization).
        seed (int, optional): Random seed for reproducibility.
        **kwargs: Additional arguments reserved for future compatibility.

    Attributes:
        memberships (nn.ModuleList): List of membership function modules for each fuzzy rule.
        coeffs (nn.Parameter): Learnable parameters (consequents) representing the linear coefficients per rule.
        act_output_ (nn.Module): Activation function module used in the output layer.
        mf_class_ (type): Class object of the selected membership function.

    Supported Membership Functions:
        - Gaussian
        - Trapezoidal
        - Triangular
        - Sigmoid
        - Bell
        - GBell
        - PiShaped
        - SShaped
        - ZShaped
        - Linear

    Supported Output Activations:
        Any activation function in torch.nn.modules.activation, including:
        ReLU, Sigmoid, Tanh, GELU, Softmax, Identity, etc.

    Supported Vanishing Strategies:
        - 'prod': Product of membership values (classical approach).
        - 'mean': Mean of membership values.
        - 'blend': A smooth blend between product and mean based on log-strength scaling.

    Example:
        >>> model = CustomANFIS(input_dim=4, num_rules=5, output_dim=3, mf_class="Gaussian",
        ...                     task="classification", act_output="Softmax", vanishing_strategy="blend")
        >>> output = model(torch.randn(32, 4))
    """

    SUPPORTED_ACTIVATIONS = [
        "Identity", "ReLU", "RReLU", "Hardtanh", "ReLU6",
        "Sigmoid", "Hardsigmoid", "Tanh", "SiLU", "Mish", "Hardswish", "ELU",
        "CELU", "SELU", "GELU", "Hardshrink", "LeakyReLU",
        "LogSigmoid", "Softplus", "Softshrink", "PReLU",
        "Softsign", "Tanhshrink", "Softmin", "Softmax", "LogSoftmax",
    ]

    SUPPORT_MEMBERSHIP_CLASSES = {
        "Gaussian": "GaussianMembership",
        "Trapezoidal": "TrapezoidalMembership",
        "Triangular": "TriangularMembership",
        "Sigmoid": "SigmoidMembership",
        "Bell": "BellMembership",
        "PiShaped": "PiShapedMembership",
        "SShaped": "SShapedMembership",
        "GBell": "GBellMembership",
        "ZShaped": "ZShapedMembership",
        "Linear": "LinearMembership",
    }

    SUPPORTED_VANISHING_STRATEGIES = ["prod", "mean", "blend"]

    def __init__(self, input_dim=None, num_rules=None, output_dim=None, mf_class=None,
                 task="classification", vanishing_strategy="prod", act_output=None, reg_lambda=None,
                 seed=None, **kwargs):
        super().__init__()
        if not isinstance(num_rules, Integral) or num_rules < 1:
            raise ValueError("num_rules must be a positive integer")
        if reg_lambda is not None and (not np.isfinite(reg_lambda) or reg_lambda < 0):
            raise ValueError("reg_lambda must be finite and non-negative")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_rules = num_rules
        self.task = task
        self.act_output = act_output
        self.seed = seed
        self.reg_lambda = 0.0 if reg_lambda is None else reg_lambda
        self.kwargs = kwargs
        self.vanishing_strategy = "prod" if vanishing_strategy is None else vanishing_strategy
        if self.vanishing_strategy not in self.SUPPORTED_VANISHING_STRATEGIES:
            raise ValueError(f"Unsupported vanishing strategy: {vanishing_strategy}")
        if mf_class is None:
            mf_class = "Gaussian"
        if isinstance(mf_class, str):
            if mf_class not in self.SUPPORT_MEMBERSHIP_CLASSES:
                raise ValueError(f"Unsupported membership function: {mf_class}")
            factory = getattr(mfam, self.SUPPORT_MEMBERSHIP_CLASSES[mf_class])
        elif isinstance(mf_class, mfam.BaseMembership):
            factory = type(mf_class)
        elif isinstance(mf_class, type) and issubclass(mf_class, mfam.BaseMembership):
            factory = mf_class
        else:
            raise TypeError("mf_class must name a membership or supply a BaseMembership subclass or instance")
        self.mf_class = factory.__name__
        self.mf_class_ = factory
        default = {"classification": "Softmax", "binary_classification": "Sigmoid"}.get(task, "Identity")
        activation = default if act_output is None else act_output
        if activation == "None":
            activation = "Identity"
        if activation not in self.SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Unsupported output activation: {activation}")
        params = {"dim": 1} if activation in ("Softmax", "Softmin", "LogSoftmax") else {}
        self.act_output_ = getattr(nn, activation)(**params)
        with _seeded(seed):
            self.memberships = nn.ModuleList(
                deepcopy(mf_class) if isinstance(mf_class, mfam.BaseMembership) else factory(input_dim)
                for _ in range(num_rules)
            )
        self.coeffs = nn.Parameter(torch.zeros(num_rules, input_dim + 1, output_dim))

    def _get_strength_by_mean(self, memberships):
        return memberships.mean(dim=2)

    def _get_strength_by_prod(self, memberships):
        return memberships.prod(dim=2)

    def _get_strength_by_blend(self, memberships):
        product = self._get_strength_by_prod(memberships)
        mean = self._get_strength_by_mean(memberships)
        alpha = torch.sigmoid(-10 * ((product + 1e-8).log() + 6))
        return (1 - alpha) * product + alpha * mean

    def __setstate__(self, state):
        # 1.1 stored a bound method. Only keep the strategy name when re-saving.
        if state.pop("_get_strength", None) is not None:
            state["_legacy_normalization"] = True
        super().__setstate__(state)
        if getattr(self, "_legacy_normalization", False):
            for membership in self.memberships:
                if isinstance(membership, mfam.GaussianMembership):
                    membership._legacy_widths = True

    def _get_membership_strengths(self, X):
        memberships = torch.stack([membership(X) for membership in self.memberships], dim=1)
        if getattr(self, "_legacy_normalization", False):
            # Preserve the original predictions, including the 1.1 smoothing term.
            strengths = getattr(self, "_get_strength_by_" + self.vanishing_strategy)(memberships)
            return strengths / (strengths.sum(dim=1, keepdim=True) + 1e-8)
        if self.vanishing_strategy == "prod":
            # Normalize in log space to avoid losing every rule on wide inputs.
            log_values = memberships.clamp_min(torch.finfo(X.dtype).tiny).log()
            log_strengths = log_values.sum(dim=2).masked_fill((memberships <= 0).any(dim=2), -torch.inf)
            covered = torch.isfinite(log_strengths).any(dim=1, keepdim=True)
            return torch.softmax(torch.where(covered, log_strengths, 0.0), dim=1)
        if self.vanishing_strategy == "blend":
            strengths = self._get_strength_by_blend(memberships)
        else:
            strengths = self._get_strength_by_mean(memberships)
        total = strengths.sum(dim=1, keepdim=True)
        return torch.where(total > 0, strengths / total.clamp_min(torch.finfo(X.dtype).tiny), 1.0 / self.num_rules)

    def raw_output(self, X):
        """Aggregate linear consequents before the output activation."""
        weights = self._get_membership_strengths(X)
        outputs = torch.einsum("ni,rij->nrj", X, self.coeffs[:, :-1, :]) + self.coeffs[:, -1, :]
        return torch.sum(weights.unsqueeze(-1) * outputs, dim=1)

    def forward(self, X):
        return self.act_output_(self.raw_output(X))

    def _least_squares_data(self, X, y):
        inputs = torch.cat([X, X.new_ones(len(X), 1)], dim=1)
        design = (self._get_membership_strengths(X).unsqueeze(2) * inputs.unsqueeze(1)).flatten(1)
        if self.task == "classification" and (y.ndim == 1 or y.shape[1] == 1):
            y = nn.functional.one_hot(y.reshape(-1).long(), num_classes=self.output_dim)
        elif self.task == "binary_classification":
            y = 2 * y - 1
        return design, y.reshape(len(X), -1).to(design)

    @torch.no_grad()
    def update_output_weights_by_least_squares(self, X, y):
        """Solve on training rows only. Binary targets are centered at the logit threshold zero."""
        design, y = self._least_squares_data(X, y)
        if self.reg_lambda == 0:
            coeffs = torch.linalg.pinv(design) @ y
        else:
            # Accumulate normal equations in double precision for small ridge penalties.
            matrix = design.double()
            gram = matrix.T @ matrix
            gram.diagonal().add_(self.reg_lambda)
            coeffs = torch.linalg.solve(gram, matrix.T @ y.double())
        self.coeffs.copy_(coeffs.reshape_as(self.coeffs))

    def _premises(self):
        return [p for p in self.memberships.parameters() if p.requires_grad]

    @torch.no_grad()
    def set_weights(self, solution):
        """Copy a flat vector into trainable premise parameters."""
        if len(solution) != self.get_weights_size():
            raise ValueError("Incorrect number of premise parameters")
        start = 0
        for param in self._premises():
            end = start + param.numel()
            param.copy_(param.new_tensor(solution[start:end]).view_as(param))
            start = end

    def get_weights(self):
        """Return a flat copy of trainable premise parameters."""
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self._premises()])

    def get_weights_size(self):
        return sum(p.numel() for p in self._premises())


# Pickle looks up these *unmangled* method names before applying __setstate__.
# Define only the three names used by 1.1.0, outside the class body.
CustomANFIS.__get_strength_by_prod = CustomANFIS._get_strength_by_prod
CustomANFIS.__get_strength_by_mean = CustomANFIS._get_strength_by_mean
CustomANFIS.__get_strength_by_blend = CustomANFIS._get_strength_by_blend


def _model_path(directory, filename):
    path = Path(directory)
    if filename == "model.pkl" and path.suffix == ".pkl" and not path.is_dir():
        return path
    path = path / filename
    return path if path.suffix == ".pkl" else Path(str(path) + ".pkl")


def _labels(y, warn=False):
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:
        if not np.isin(y, [0, 1]).all() or not (y.sum(axis=1) == 1).all():
            raise ValueError("Expected one-hot labels or a single label per row")
        return y.argmax(axis=1)
    return column_or_1d(y, warn=warn)


def _validation_pair(validation_data, X_val, y_val):
    """Keep tuple input and allow Pipeline to transform just the validation features."""
    if X_val is not None or y_val is not None:
        if validation_data is not None or X_val is None or y_val is None:
            raise ValueError("Pass either validation_data=(X_val, y_val) or both X_val and y_val")
        return X_val, y_val
    if validation_data is not None and (not isinstance(validation_data, (list, tuple)) or len(validation_data) != 2):
        raise ValueError("validation_data must be an (X_val, y_val) pair")
    return validation_data


def _probabilities(output):
    if output.shape[1] == 1:
        positive = output.sigmoid()
        return torch.cat((1 - positive, positive), dim=1)
    return output.softmax(dim=1)


class AnfisClassifierMixin(ClassifierMixin):
    """Class labels and probability columns follow the order of ``classes_``."""

    def predict_proba(self, X):
        """Return one column per class, including both binary classes."""
        output = self._predict_tensor(X)
        if getattr(self.network, "_legacy_normalization", False):
            if isinstance(self.network.act_output_, nn.Sigmoid) and output.shape[1] == 1:
                return torch.cat((1 - output, output), dim=1).cpu().numpy()
            if isinstance(self.network.act_output_, nn.Softmax) and output.shape[1] > 1:
                return output.cpu().numpy()
        return _probabilities(output).cpu().numpy()

    def predict(self, X):
        """Predict labels in their original encoding."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def score(self, X, y, sample_weight=None):
        """Return mean classification accuracy."""
        return super().score(X, _labels(y), sample_weight=sample_weight)


class AnfisRegressorMixin(RegressorMixin):
    """Match the target dimensionality supplied on the first batch of a fit."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def _more_tags(self):
        return {"multioutput": True}

    def predict(self, X):
        """Predict one or more continuous targets."""
        predictions = self._predict_tensor(X).cpu().numpy()
        # Pickles from versions through 1.2.0 always returned a matrix.
        if not hasattr(self, "target_ndim_"):
            return predictions
        predictions = predictions.astype(np.float64, copy=False)
        return predictions.ravel() if self.target_ndim_ == 1 else predictions


def _fitted_alias(name):
    """Preserve the public 1.2.0 attribute names while storing fitted state with a trailing underscore."""
    return property(lambda self: getattr(self, name + "_", None),
                    lambda self, value: setattr(self, name + "_", value))


class BaseAnfis(BaseEstimator):
    """Shared data handling, prediction, evaluation and persistence."""

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()
    network = _fitted_alias("network")
    optimizer = _fitted_alias("optimizer")
    early_stopper = _fitted_alias("early_stopper")
    criterion = _fitted_alias("criterion")
    size_input = _fitted_alias("size_input")
    size_output = _fitted_alias("size_output")
    valid_mode = _fitted_alias("valid_mode")
    loss_train = _fitted_alias("loss_train")
    loss_valid = _fitted_alias("loss_valid")

    def __init__(self, num_rules, mf_class, task="classification", vanishing_strategy="prod",
                 act_output=None, reg_lambda=None, seed=None):
        self.num_rules = num_rules
        self.mf_class = mf_class
        self._initial_task = "regression" if isinstance(self, RegressorMixin) else task
        self.act_output = act_output
        self.vanishing_strategy = vanishing_strategy
        self.reg_lambda = reg_lambda
        self.seed = seed

    @property
    def task(self):
        return self.task_ if hasattr(self, "task_") else self._initial_task

    def __setstate__(self, state):
        network = state.get("network_", state.get("network"))
        if getattr(network, "_legacy_normalization", False):
            state.setdefault("n_features_in_", network.input_dim)
            state.setdefault("device_", str(network.coeffs.device))
            state.setdefault("is_fitted_", True)
            state.setdefault("valid_rate", None)
        for key in ("network", "optimizer", "early_stopper", "criterion", "size_input", "size_output",
                    "valid_mode", "loss_train", "loss_valid", "task"):
            if key in state:
                state[key + "_"] = state.pop(key)
        super().__setstate__(state)

    def __sklearn_is_fitted__(self):
        return getattr(self, "is_fitted_", False)

    def set_seed(self, seed):
        """Set the seed for the next fit."""
        self.seed = seed
        return self

    def _criterion(self):
        return {"classification": nn.CrossEntropyLoss, "binary_classification": nn.BCEWithLogitsLoss}.get(
            self.task, nn.MSELoss
        )()

    def _tensors(self, X, y):
        features = torch.as_tensor(np.require(X, requirements=["C", "W"]), dtype=torch.float32, device=self.device_)
        y = np.require(y, requirements=["C", "W"])
        if self.task == "classification":
            targets = torch.as_tensor(y, dtype=torch.long, device=self.device_)
        else:
            targets = torch.as_tensor(y, dtype=torch.float32, device=self.device_).reshape(len(X), -1)
        return features, targets

    def _validate_batch(self, X, y, *, reset):
        X, y = validate_data(self, X, y, reset=reset, dtype=np.float32, multi_output=True)
        if isinstance(self, ClassifierMixin):
            y = _labels(y, warn=reset)
            check_classification_targets(y)
        else:
            y = check_array(y, ensure_2d=False, dtype=np.float32, input_name="y")
        return X, y

    def _split(self, X, y, validation_data=None, classes=None):
        X, y = self._validate_batch(X, y, reset=True)
        classification = isinstance(self, ClassifierMixin)
        rate = self.valid_rate
        if rate is not None and not 0 <= rate < 1:
            raise ValueError("valid_rate must be None or in [0, 1)")
        self.valid_mode = validation_data is not None or bool(rate)
        if validation_data is not None:
            X_val, y_val = self._validate_batch(*validation_data, reset=False)
        elif rate:
            X, X_val, y, y_val = train_test_split(
                X, y, test_size=rate, random_state=self.seed, stratify=y if classification else None,
            )
        self.size_input = self.n_features_in_
        self.n_train_samples_ = len(X)
        self.n_validation_samples_ = len(X_val) if self.valid_mode else 0
        if classification:
            encoder = LabelEncoder().fit(y if classes is None else classes)
            self.classes_ = encoder.classes_
            if len(self.classes_) < 2:
                raise ValueError("Training requires at least two classes, got one class")
            y = encoder.transform(y)
            if self.valid_mode:
                y_val = encoder.transform(y_val)
            binary = len(self.classes_) == 2
            self.task_ = "binary_classification" if binary else "classification"
            self.size_output = 1 if binary else len(self.classes_)
        else:
            self.target_ndim_ = y.ndim
            self.size_output = 1 if y.ndim == 1 else y.shape[1]
            self.task_ = "regression" if self.size_output == 1 else "multi_regression"
            if self.valid_mode and y_val.reshape(len(X_val), -1).shape[1] != self.size_output:
                raise ValueError("Training and validation target counts must match")
        train = self._tensors(X, y)
        valid = self._tensors(X_val, y_val) if self.valid_mode else (None, None)
        return train, valid

    def _make_network(self, input_dim=None):
        # The estimator applies sigmoid/softmax once, only for probability prediction.
        activation = self.act_output
        if isinstance(self, ClassifierMixin) and activation in (None, "Sigmoid", "Softmax", "LogSoftmax"):
            activation = "Identity"
        return CustomANFIS(input_dim or self.size_input, self.num_rules, self.size_output, self.mf_class,
                           self.task, self.vanishing_strategy, activation, self.reg_lambda)

    @torch.no_grad()
    def _predict_tensor(self, X):
        check_is_fitted(self, "is_fitted_")
        X = validate_data(self, X, dtype=np.float32, reset=False)
        self.network.eval()
        return self.network(torch.as_tensor(np.require(X, requirements=["C", "W"]), device=self.device_))

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Evaluate predictions with PerMetrics names or a mapping of metric options."""
        problem = "classification" if isinstance(self, ClassifierMixin) else "regression"
        shape = (len(y_true), self.n_features_in_) if self.__sklearn_is_fitted__() else None
        return get_metrics(problem, y_true, y_pred, list_metrics, testcase=None, X_shape=shape)

    def save_training_loss(self, save_path="history", filename="loss.csv"):
        """
        Save training loss history to a CSV file.

        Parameters
        ----------
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving loss history (default: "loss.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.loss_train is None:
            print(f"{self.__class__.__name__} model doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train) + 1)), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_evaluation_metrics(self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"):
        """
        Save evaluation metrics to a CSV file.

        Parameters
        ----------
        y_true : array-like
            Ground truth values.
        y_pred : array-like
            Model predictions.
        list_metrics : list of str, optional
            Metrics for evaluation. Defaults depend on the task.
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving metrics (default: "metrics.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        df = pd.DataFrame.from_dict(results, orient='index').T
        df.to_csv(f"{save_path}/{filename}", index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save true and predicted values to a CSV file.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input features.
        y_true : array-like
            True values.
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving predicted values (default: "y_predicted.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        y_pred = self.predict(X)
        data = {}
        for name, array in (("y_true", y_true), ("y_pred", y_pred)):
            columns = np.asarray(array).reshape(len(y_pred), -1)
            for i, column in enumerate(columns.T):
                data[name if columns.shape[1] == 1 else f"{name}_{i}"] = column
        pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_model(self, save_path="history", filename="model.pkl"):
        """
        Save the trained model to a pickle file.

        Parameters
        ----------
        save_path : str, optional
            Directory or full .pkl path (default directory is "history").
        filename : str, optional
            Filename for saving model, with ".pkl" extension (default: "model.pkl").
        """
        path = _model_path(save_path, filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load_model(load_path="history", filename="model.pkl") -> EstimatorType:
        """
        Load a trusted pickle file and return the restored estimator.

        Parameters
        ----------
        load_path : str, optional
            Directory or full .pkl path (default directory is "history").
        filename : str, optional
            Filename of the saved model (default: "model.pkl").

        Returns
        -------
        BaseAnfis
            The loaded model.
        """
        with _model_path(load_path, filename).open("rb") as stream:
            return pickle.load(stream)


class BaseGdAnfis(BaseAnfis):
    """Mini-batch gradient training with optional validation and early stopping."""

    hybrid = False
    SUPPORTED_OPTIMIZERS = [name for name in (
        "Adafactor", "Adadelta", "Adagrad", "Adam", "Adamax", "AdamW", "ASGD",
        "LBFGS", "NAdam", "RAdam", "RMSprop", "Rprop", "SGD",
    ) if hasattr(torch.optim, name)]

    def __init__(self, num_rules=10, mf_class="Gaussian", vanishing_strategy="prod", act_output=None,
                 reg_lambda=None, epochs=1000, batch_size=16, optim="Adam", optim_params=None,
                 early_stopping=True, n_patience=10, epsilon=0.001, valid_rate=0.1,
                 seed=42, verbose=True, device=None):
        super().__init__(num_rules, mf_class, vanishing_strategy=vanishing_strategy, act_output=act_output,
                         reg_lambda=reg_lambda, seed=seed)
        self.epochs = epochs
        self.batch_size = batch_size
        self.optim = optim
        self.optim_params = optim_params
        self.early_stopping = early_stopping
        self.n_patience = n_patience
        self.epsilon = epsilon
        self.valid_rate = valid_rate
        self.verbose = verbose
        self.device = device

    def _device(self):
        if self.device in ("gpu", "cuda"):
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable. Use device='cpu'.")
            return "cuda"
        if self.device not in (None, "cpu"):
            raise ValueError("device must be None, 'cpu', 'gpu' or 'cuda'")
        return "cpu"

    def process_data(self, X, y, validation_data=None):
        """Encode labels and create a shuffled loader with a separate random generator."""
        self.device_ = self._device()
        train, valid = self._split(X, y, validation_data)
        generator = None if self.seed is None else torch.Generator().manual_seed(int(self.seed))
        loader = DataLoader(TensorDataset(*train), batch_size=self.batch_size, shuffle=True, generator=generator)
        return loader, *valid

    def build_model(self):
        """Build a fresh network and optimizer on each fit."""
        if self.optim not in self.SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer: {self.optim}")
        self.early_stopper = EarlyStopper(self.n_patience, self.epsilon) if self.early_stopping else None
        self.network = self._make_network().to(self.device_)
        if self.hybrid:
            self.network.coeffs.requires_grad_(False)
        params = [p for p in self.network.parameters() if p.requires_grad]
        self.optimizer = getattr(torch.optim, self.optim)(params, **(self.optim_params or {}))
        self.criterion = self._criterion()

    def fit(self, X, y, validation_data=None, *, X_val=None, y_val=None):
        """Train on X and y. Either validation_data or separate X_val and y_val override valid_rate."""
        self.__dict__.pop("is_fitted_", None)
        validation_data = _validation_pair(validation_data, X_val, y_val)
        if not isinstance(self.epochs, Integral) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        with _seeded(self.seed, self._device()):
            data = self.process_data(X, y, validation_data)
            self.build_model()
            self._fit(data)
        self.is_fitted_ = True
        return self

    def _train_batch(self, X, y):
        def closure():
            self.optimizer.zero_grad()
            loss = self.criterion(self.network(X), y)
            if self.reg_lambda:
                loss = loss + self.reg_lambda * sum(p.square().sum() for p in self.network.parameters() if p.requires_grad)
            loss.backward()
            return loss

        if isinstance(self.optimizer, torch.optim.LBFGS):
            return self.optimizer.step(closure).item()
        loss = closure()
        self.optimizer.step()
        return loss.item()

    def _fit(self, data):
        loader, X_valid, y_valid = data
        self.loss_train, self.loss_valid = [], []
        best_loss, best_state = float("inf"), None
        if self.hybrid:
            self.network.update_output_weights_by_least_squares(*loader.dataset.tensors)
        for epoch in range(1, self.epochs + 1):
            self.network.train()
            total = sum(len(X) * self._train_batch(X, y) for X, y in loader)
            train_loss = total / len(loader.dataset)
            self.loss_train.append(train_loss)
            self.network.eval()
            if self.hybrid:
                self.network.update_output_weights_by_least_squares(*loader.dataset.tensors)
            monitored = train_loss
            if self.valid_mode:
                with torch.no_grad():
                    monitored = self.criterion(self.network(X_valid), y_valid).item()
                self.loss_valid.append(monitored)
            if not np.isfinite(train_loss) or not np.isfinite(monitored):
                raise FloatingPointError("Non-finite training or validation loss")
            if monitored < best_loss:
                self.best_epoch_ = epoch
                best_loss = monitored
                if self.early_stopping:
                    best_state = deepcopy(self.network.state_dict())
            if self.verbose:
                validation = f", Validation loss: {monitored:.6f}" if self.valid_mode else ""
                print(f"Epoch {epoch}, Train loss: {train_loss:.6f}{validation}")
            if self.early_stopping and self.early_stopper.early_stop(monitored):
                break
        if best_state is not None:
            self.network.load_state_dict(best_state)


class BaseClassicAnfis(BaseGdAnfis):
    """Alternate premise updates and least squares on the entire training partition."""

    hybrid = True


class _BioObjective:
    """Picklable MEALPY objective without a reference to the running optimizer."""

    def __init__(self, network, train, valid, name, parallel):
        self.network = network
        self.train = train
        self.evaluation = train if valid[0] is None else valid
        self.name = name
        self.parallel = parallel

    @torch.no_grad()
    def __call__(self, solution):
        # PyTorch may share tensor storage across processes as well as threads.
        network = deepcopy(self.network) if self.parallel else self.network
        network.set_weights(solution)
        network.update_output_weights_by_least_squares(*self.train)
        X, y = self.evaluation
        output = network(X)
        task = "regression"
        if network.task in ("classification", "binary_classification"):
            task = "classification"
            y = y.reshape(-1).long()
            output = _probabilities(output)
            if self.name not in PROBABILITY_METRICS:
                output = output.argmax(dim=1)
        metrics = get_metrics(task, y.numpy(), output.numpy(), [self.name], testcase=None, X_shape=tuple(X.shape))
        score = float(np.mean(metrics[self.name]))
        if not np.isfinite(score):
            raise ValueError(f"Non-finite fitness for {self.name}")
        return score


class BaseBioAnfis(BaseAnfis):
    """Optimize premises with MEALPY, fitting consequents only on training rows."""

    SUPPORTED_OPTIMIZERS = list(get_all_optimizers(verbose=False))
    SUPPORTED_CLS_OBJECTIVES = get_all_classification_metrics()
    SUPPORTED_REG_OBJECTIVES = get_all_regression_metrics()

    def __init__(self, num_rules=10, mf_class="Gaussian", vanishing_strategy="prod", act_output=None,
                 reg_lambda=None, optim="BaseGA", optim_params=None, obj_name=None, seed=42, verbose=True,
                 lb=None, ub=None, mode="single", n_workers=None, termination=None, valid_rate=None):
        super().__init__(num_rules, mf_class, vanishing_strategy=vanishing_strategy, act_output=act_output,
                         reg_lambda=reg_lambda, seed=seed)
        self.optim = optim
        self.optim_params = optim_params
        self.obj_name = obj_name
        self.verbose = verbose
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.valid_rate = valid_rate

    def set_optim_and_paras(self, optim=None, optim_params=None):
        self.optim = optim
        self.optim_params = optim_params

    def _set_optimizer(self, optim, optim_params):
        if isinstance(optim, str):
            if optim not in self.SUPPORTED_OPTIMIZERS:
                raise ValueError(f"Unknown MEALPY optimizer: {optim}")
            params = {"epoch": 300, "pop_size": 30} if optim_params is None else optim_params
            return get_all_optimizers(verbose=False)[optim](**params)
        if isinstance(optim, Optimizer):
            instance = deepcopy(optim)
            params = dict(optim_params or {})
            if "name" in params:
                instance.name = params.pop("name")
            if params:
                instance.set_parameters(params)
            return instance
        raise TypeError("optim must be a MEALPY class name or Optimizer instance")

    def get_name(self):
        return f"{self.optimizer.name}-ANFIS-{self.optim_params}"

    def build_model(self):
        self.network = self._make_network().eval()
        self.optimizer = self._set_optimizer(self.optim, self.optim_params)

    @staticmethod
    def _set_lb_ub(lb, ub, n_dims):
        def expand(value, default):
            values = np.asarray(default if value is None else value, dtype=float).ravel()
            if len(values) not in (1, n_dims) or not np.isfinite(values).all():
                raise ValueError(f"Bounds must have length 1 or {n_dims} and be finite")
            return np.broadcast_to(values, (n_dims,)).copy()

        lower, upper = expand(lb, -1), expand(ub, 1)
        if np.any(lower >= upper):
            raise ValueError("Every lower bound must be smaller than its upper bound")
        return lower, upper

    def _workers(self):
        if self.mode not in ("single", "swarm", "thread", "process"):
            raise ValueError("mode must be single, swarm, thread or process")
        if self.mode in ("single", "swarm"):
            if self.n_workers is not None:
                raise ValueError("n_workers is only used in thread or process mode")
            return None
        # MEALPY 3.1 defaults to four workers even on hosts where it rejects
        # that count when passed explicitly. Respect its bounds in both cases.
        cpus = os.cpu_count() or 1
        limit = min(61, cpus - 1) if self.mode == "process" else min(32, cpus + 4)
        if limit < 2:
            raise ValueError("MEALPY process mode requires at least three CPUs. Use thread or swarm instead.")
        if self.n_workers is None:
            return min(4, limit)
        if not isinstance(self.n_workers, Integral) or not 2 <= self.n_workers <= limit:
            raise ValueError(f"n_workers must be an integer from 2 to {limit} for {self.mode} mode")
        return int(self.n_workers)

    def fit(self, X, y, validation_data=None, *, X_val=None, y_val=None):
        """Use validation_data or separate X_val and y_val for fitness, otherwise follow valid_rate."""
        self.__dict__.pop("is_fitted_", None)
        validation_data = _validation_pair(validation_data, X_val, y_val)
        self.device_ = "cpu"
        objectives = self.SUPPORTED_CLS_OBJECTIVES if isinstance(self, ClassifierMixin) else self.SUPPORTED_REG_OBJECTIVES
        if self.obj_name not in objectives:
            raise ValueError(f"Unsupported objective for this task: {self.obj_name}")
        workers = self._workers()
        with _seeded(self.seed):
            train, valid = self._split(X, y, validation_data)
            self.build_model()
        if self.mode in ("thread", "process") and not self.optimizer.is_parallelizable:
            raise ValueError(f"{self.optimizer.name} does not support parallel evaluation")
        lb, ub = self._set_lb_ub(self.lb, self.ub, self.network.get_weights_size())
        objective = _BioObjective(self.network, train, valid, self.obj_name, self.mode in ("thread", "process"))
        problem = {"obj_func": objective, "bounds": FloatVar(lb=lb, ub=ub), "minmax": objectives[self.obj_name],
                   "log_to": "console" if self.verbose else None}
        self.optimizer.solve(problem, mode=self.mode, n_workers=workers,
                             termination=deepcopy(self.termination), seed=None if self.seed is None else int(self.seed))
        self.mode_ = self.optimizer.mode
        self.n_workers_ = self.optimizer.n_workers
        self.network.set_weights(self.optimizer.g_best.solution)
        self.network.update_output_weights_by_least_squares(*train)
        self.loss_train = np.asarray(self.optimizer.history.list_global_best_fit)
        self.fitness_history_ = self.loss_train
        self.is_fitted_ = True
        return self

    def objective_function(self, solution):
        """Evaluate a premise vector on the original fitness partition without changing predictions."""
        check_is_fitted(self, "is_fitted_")
        objective = self.optimizer.problem.obj_func
        return _BioObjective(self.network, objective.train, objective.evaluation, self.obj_name, True)(solution)
