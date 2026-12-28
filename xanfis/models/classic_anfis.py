#!/usr/bin/env python
# Created by "Thieu" at 07:14, 14/04/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from xanfis.models.base_anfis import AnfisClassifierMixin, AnfisRegressorMixin, BaseClassicAnfis


class AnfisClassifier(AnfisClassifierMixin, BaseClassicAnfis):
    """
    Classic Adaptive Neuro-Fuzzy Inference System (ANFIS) Classifier

    This classifier implements a traditional ANFIS model for classification tasks (binary and multi-class), where:
      - The parameters of the fuzzy membership functions are updated using a gradient descent-based algorithm.
      - The parameters of the output layer are estimated analytically using either the pseudo-inverse method or
        Ridge regression.

    The architecture supports flexible configuration of fuzzy rules, membership function types, output activation,
    and various optimization strategies for training.

    Attributes
    ----------
    classes_ : np.ndarray
        Unique class labels inferred from the training target data.
    size_input : int
        Number of input features.
    size_output : int
        Number of output neurons, determined by the number of classes.
    task : str
        Type of classification task: "binary_classification" or "classification" (multi-class).
    network : nn.Module
        The internal ANFIS network model built dynamically during training.

    Parameters
    ----------
    num_rules : int, optional (default=10)
        Number of fuzzy rules to be used in the rule base.
    mf_class : str, optional (default="Gaussian")
        Type of membership function used in the fuzzy layer.
    vanishing_strategy : str or None, optional (default="prod")
        Strategy to address vanishing rule strengths, if any.
    act_output : str or None, optional (default=None)
        Activation function applied at the output layer.
    reg_lambda : float or None, optional (default=None)
        Regularization strength for Ridge regression (if used in output parameter estimation).
    epochs : int, optional (default=1000)
        Number of training iterations.
    batch_size : int, optional (default=16)
        Number of samples per batch during training.
    optim : str, optional (default="Adam")
        Name of the optimizer to use for training the membership function parameters.
    optim_params : dict or None, optional (default=None)
        Dictionary of optimizer hyperparameters, such as learning rate or momentum.
    early_stopping : bool, optional (default=True)
        Whether to apply early stopping during training based on validation loss.
    n_patience : int, optional (default=10)
        Number of epochs with no improvement before early stopping is triggered.
    epsilon : float, optional (default=0.001)
        Minimum improvement in validation loss to continue training.
    valid_rate : float, optional (default=0.1)
        Fraction of training data reserved for validation.
    seed : int, optional (default=42)
        Random seed used for reproducibility.
    verbose : bool, optional (default=True)
        Whether to print training progress and validation results.
    device : str, optional (default = None)
        Device to run the model on (e.g., "cpu" or "gpu").
    """


class AnfisRegressor(AnfisRegressorMixin, BaseClassicAnfis):
    """
    Adaptive Neuro-Fuzzy Inference System (ANFIS) Regressor for predicting continuous values.

    This classifier implements a traditional ANFIS model for regression tasks (single and multi-output), where:
      - The parameters of the fuzzy membership functions are updated using a gradient descent-based algorithm.
      - The parameters of the output layer are estimated analytically using either the pseudo-inverse method or
        Ridge regression.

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
        Number of fuzzy rules (default is 10).
    mf_class : str, optional
        Membership function class (default is "Gaussian").
    vanishing_strategy : str or None, optional
        Strategy for calculating rule strengths (default is None).
    act_output : str, optional
        Activation function for the output layer (default is None).
    reg_lambda : float or None, optional
        Regularization strength for the output layer (default is None).
    epochs : int, optional
        Number of epochs for training (default is 1000).
    batch_size : int, optional
        Size of the mini-batch during training (default is 16).
    optim : str, optional
        Optimization algorithm (default is "Adam").
    optim_params : dict or None, optional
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
