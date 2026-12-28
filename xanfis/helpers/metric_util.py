"""PerMetrics evaluation and scikit-learn scoring adapters."""

from functools import partial

import numpy as np
from permetrics import ClassificationMetric, RegressionMetric
from sklearn.model_selection import (  # noqa: F401 - existing public imports
    cross_val_score, cross_val_predict, cross_validate, learning_curve,
    permutation_test_score, validation_curve,
)


SHAPE_METRICS = frozenset({"RSE", "ACOD", "AR2"})
PROBABILITY_METRICS = frozenset({
    "TKAS", "APS", "ECE", "MCE", "ROC-AUC", "ROC", "AUC", "GINI", "CEL", "HGL", "KLDL", "BSL",
})


def get_all_regression_metrics():
    """Return regression objectives with an optimization direction and no sample axis."""
    return {name: info["type"] for name, info in RegressionMetric.SUPPORT.items()
            if name not in ("RE", "RB", "AE", "SE", "SLE") and info["type"] in ("min", "max")}


def get_all_classification_metrics():
    """Return classification objectives and their optimization directions."""
    return {name: info["type"] for name, info in ClassificationMetric.SUPPORT.items()
            if info["type"] in ("min", "max")}


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test", X_shape=None):
    """Evaluate short metric names or a mapping of names to PerMetrics keyword arguments.

    For classification, pass probabilities for ranking, calibration or probability
    losses. A matrix can also be used for label metrics when all classes are present.
    """
    if problem not in ("classification", "regression"):
        raise ValueError("problem must be 'classification' or 'regression'")
    classification = problem == "classification"
    if metrics is None:
        metrics = ("AS", "RS") if classification else ("MSE", "MAE")
    if isinstance(metrics, (list, tuple)):
        metrics = dict.fromkeys(metrics)
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a list, tuple or dict")
    evaluator = ClassificationMetric if classification else RegressionMetric
    y_true = np.asarray(y_true)
    if classification and y_true.ndim == 2:
        y_true = y_true.ravel() if y_true.shape[1] == 1 else y_true.argmax(axis=1)
    predictions = np.asarray(y_pred)
    results = {}
    for name, options in metrics.items():
        if name not in evaluator.SUPPORT:
            raise ValueError(f"Unknown {problem} metric: {name}")
        values = predictions
        params = dict(options or {})
        if name in SHAPE_METRICS and X_shape is not None:
            params.setdefault("X_shape", X_shape)
        if classification and name not in PROBABILITY_METRICS:
            if predictions.ndim == 2 and predictions.shape[1] > 1:
                labels = np.unique(y_true)
                if len(labels) != predictions.shape[1]:
                    raise ValueError("Pass class labels or include all classes in y_true")
                values = labels[predictions.argmax(axis=1)]
            if not set(np.unique(y_true)).issubset({0, 1}):
                params.setdefault("average", "weighted")
        key = f"{name}_{testcase}" if testcase else name
        results[key] = evaluator(y_true, values).get_metric_by_name(name, params)[name]
    return results


def _score(estimator, X, y, *, task, name, sign):
    predict = estimator.predict_proba if task == "classification" and name in PROBABILITY_METRICS else estimator.predict
    result = get_metrics(task, y, predict(X), [name], testcase=None, X_shape=np.shape(X))
    return sign * float(np.mean(result[name]))


def get_metric_sklearn(task="classification", metric_names=None):
    """Build scalar scorers for cross-validation. Losses have a negative sign."""
    if task not in ("classification", "regression"):
        raise ValueError("Unknown task")
    registry = get_all_classification_metrics() if task == "classification" else get_all_regression_metrics()
    scorers = {}
    for name in metric_names or ():
        if name not in registry:
            raise ValueError(f"Unknown {task} objective: {name}")
        sign = -1 if registry[name] == "min" else 1
        scorers[name] = partial(_score, task=task, name=name, sign=sign)
    return scorers
