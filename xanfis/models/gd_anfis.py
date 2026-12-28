#!/usr/bin/env python
# Created by "Thieu" at 22:09, 10/04/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from xanfis.models.base_anfis import AnfisClassifierMixin, AnfisRegressorMixin, BaseGdAnfis


class GdAnfisClassifier(AnfisClassifierMixin, BaseGdAnfis):
    """
    Adaptive Neuro-Fuzzy Inference System (ANFIS) Classifier for predicting class labels.

    This class integrates Adaptive Neuro-Fuzzy Inference System (ANFIS) with gradient-based optimization
    techniques for classification tasks. It supports both binary and multi-class classification, enabling
    users to perform predictions on categorical target variables.

    Attributes
    ----------
    classes_ : array-like, shape (n_classes,)
        List of unique class labels determined during the fitting process.
    size_input : int
        Number of input features (set during training).
    size_output : int
        Number of output classes (set during training).
    task : str
        The type of classification task ("binary_classification" or "classification").
    network : nn.Module
        The ANFIS model instance.

    Parameters
    ----------
    num_rules : int, optional
        Number of fuzzy rules for the ANFIS model (default is 10).
    mf_class : str, optional
        Membership function class (default is "Gaussian").
    vanishing_strategy : str or None, optional
        Strategy for calculating rule strengths (default is 'prod').
    act_output : str, optional
        Activation function for the output layer (default is None).
    reg_lambda : float or None, optional
        Regularization parameter (default is None).
    epochs : int, optional
        Number of epochs for training (default is 1000).
    batch_size : int, optional
        Size of the mini-batch during training (default is 16).
    optim : str, optional
        Optimization algorithm (default is "Adam").
    optim_params : dict, optional
        Additional parameters for the optimizer (default is None).
    early_stopping : bool, optional
        Flag to enable early stopping during training (default is True).
    n_patience : int, optional
        Number of epochs to wait for improvement before stopping (default is 10).
    epsilon : float, optional
        Tolerance for improvement (default is 0.001).
    valid_rate : float, optional
        Proportion of data to use for validation (default is 0.1).
    seed : int, optional
        Random seed for reproducibility (default is 42).
    verbose : bool, optional
        Flag to enable verbose output during training (default is True).
    device : str, optional (default = None)
        Device to run the model on (e.g., "cpu" or "gpu").
    """


class GdAnfisRegressor(AnfisRegressorMixin, BaseGdAnfis):
    """
    Adaptive Neuro-Fuzzy Inference System (ANFIS) Regressor for predicting continuous values.

    This class integrates Adaptive Neuro-Fuzzy Inference System (ANFIS) with gradient-based optimization
    techniques for regression tasks. It supports both single-output and multi-output regression, allowing
    users to perform predictions on continuous target variables.

    Attributes
    ----------
    size_input : int
        Number of input features (set during training).
    size_output : int
        Number of output features (set during training).
    task : str
        The type of regression task ("regression" or "multi_regression").
    network : nn.Module
        The ANFIS model instance.

    Parameters
    ----------
    num_rules : int, optional
        Number of fuzzy rules for the ANFIS model (default is 10).
    mf_class : str, optional
        Membership function class (default is "Gaussian").
    vanishing_strategy : str or None, optional
        Strategy for calculating rule strengths (default is 'prod').
    act_output : str, optional
        Activation function for the output layer (default is None).
    reg_lambda : float or None, optional
        Regularization parameter (default is None).
    epochs : int, optional
        Number of epochs for training (default is 1000).
    batch_size : int, optional
        Size of the mini-batch during training (default is 16).
    optim : str, optional
        Optimization algorithm (default is "Adam").
    optim_params : dict, optional
        Additional parameters for the optimizer (default is None).
    early_stopping : bool, optional
        Flag to enable early stopping during training (default is True).
    n_patience : int, optional
        Number of epochs to wait for improvement before stopping (default is 10).
    epsilon : float, optional
        Tolerance for improvement (default is 0.001).
    valid_rate : float, optional
        Proportion of data to use for validation (default is 0.1).
    seed : int, optional
        Random seed for reproducibility (default is 42).
    verbose : bool, optional
        Flag to enable verbose output during training (default is True).
    device : str, optional (default = None)
        Device to run the model on (e.g., "cpu" or "gpu").
    """
