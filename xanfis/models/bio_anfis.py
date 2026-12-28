#!/usr/bin/env python
# Created by "Thieu" at 22:19, 10/04/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from xanfis.models.base_anfis import AnfisClassifierMixin, AnfisRegressorMixin, BaseBioAnfis


class BioAnfisClassifier(AnfisClassifierMixin, BaseBioAnfis):
    """
    A Bio-based ANFIS Classifier that extends the BaseBioAnfis class and implements
    the ClassifierMixin interface from Scikit-Learn for classification tasks.

    This class integrates bio-inspired optimization algorithms for training an Adaptive
    Neuro-Fuzzy Inference System (ANFIS) model, supporting both binary and multi-class
    classification tasks.

    Attributes
    ----------
    classes_ : np.ndarray
        Unique classes found in the target variable.

    Parameters
    ----------
    num_rules : int, optional
        Number of fuzzy rules (default is 10).
    mf_class : str, optional
        Membership function class (default is "Gaussian").
    vanishing_strategy : str or None, optional
        Strategy for calculating rule strengths (default is 'prod').
    act_output : any, optional
        Activation function for the output layer (default is None).
    reg_lambda : float or None, optional
        Regularization parameter (default is None). This is used for regularizing the model.
    optim : str, optional
        The optimization algorithm to use (default is "BaseGA").
    optim_params : dict, optional
        Parameters for the optimizer (default is None).
    obj_name : str, optional
        The objective name for the optimization (default is "F1S").
    seed : int, optional
        Random seed for reproducibility (default is 42).
    verbose : bool, optional
        Whether to print detailed logs during fitting (default is True).
    lb : int, float, list, tuple, np.ndarray, optional.
        Lower bounds for optimization (default is (-1.0,)).
    ub : int, float, list, tuple, np.ndarray, optional.
        Upper bounds for optimization (default is (1.0,)).
    mode : str, optional
        Mode for optimization (default is 'single').
    n_workers : int, optional
        Number of workers for parallel processing (default is None).
    termination : any, optional
        Termination criteria for optimization (default is None).
    valid_rate : float or None, optional
        Fraction to hold out for fitness evaluation. Defaults to training fitness.
    """

    def __init__(self, num_rules=10, mf_class="Gaussian", vanishing_strategy="prod", act_output=None, reg_lambda=None,
                 optim="BaseGA", optim_params=None, obj_name="F1S", seed=42, verbose=True,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None, valid_rate=None):
        super().__init__(num_rules, mf_class, vanishing_strategy, act_output, reg_lambda,
                         optim, optim_params, obj_name, seed, verbose,
                         lb, ub, mode, n_workers, termination, valid_rate)


class BioAnfisRegressor(AnfisRegressorMixin, BaseBioAnfis):
    """
    A Bio-based ANFIS Regressor that extends the BaseBioAnfis class and implements
    the RegressorMixin interface from Scikit-Learn for regression tasks.

    This class integrates bio-inspired optimization algorithms for training an Adaptive
    Neuro-Fuzzy Inference System (ANFIS) model, supporting both single-output and multi-output
    regression tasks.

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
        Strategy for calculating rule strengths (default is 'prod').
    act_output : any, optional
        Activation function for the output layer (default is None).
    reg_lambda : float or None, optional
        Regularization parameter (default is None). This is used for regularizing the model.
    optim : str, optional
        The optimization algorithm to use (default is "BaseGA").
    optim_params : dict, optional
        Parameters for the optimizer (default is None).
    obj_name : str, optional
        The objective name for the optimization (default is "MSE").
    seed : int, optional
        Random seed for reproducibility (default is 42).
    verbose : bool, optional
        Whether to print detailed logs during fitting (default is True).
    lb : int, float, list, tuple, np.ndarray, optional.
        Lower bounds for optimization (default is (-1.0,)).
    ub : int, float, list, tuple, np.ndarray, optional.
        Upper bounds for optimization (default is (1.0,)).
    mode : str, optional
        Mode for optimization (default is 'single').
    n_workers : int, optional
        Number of workers for parallel processing (default is None).
    termination : any, optional
        Termination criteria for optimization (default is None).
    valid_rate : float or None, optional
        Fraction to hold out for fitness evaluation. Defaults to training fitness.
    """

    def __init__(self, num_rules=10, mf_class="Gaussian", vanishing_strategy="prod", act_output=None, reg_lambda=None,
                 optim="BaseGA", optim_params=None, obj_name="MSE", seed=42, verbose=True,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None, valid_rate=None):
        super().__init__(num_rules, mf_class, vanishing_strategy, act_output, reg_lambda,
                         optim, optim_params, obj_name, seed, verbose,
                         lb, ub, mode, n_workers, termination, valid_rate)
