# Changelog

## 1.2.1 · Unreleased

- Added a three-way data split and validation routing through scikit-learn pipelines.
- Validate DataFrame columns across fit, validation, prediction and incremental updates. Fit Box-Cox and Yeo–Johnson per feature.
- **Regression** now matches the training target shape. Use `y.reshape(-1, 1)` to retain column predictions. Older saved models keep their original shape until refit.
- Tested all 12 estimators with grid search and out-of-fold predictions. Seeded fits isolate PyTorch state and MEALPY reports the effective mode and worker count.
- Added classification and regression examples comparing Deep and Bio ANFIS in pipelines with nested cross-validation.

## [1.2.0](https://github.com/thieu1995/X-ANFIS/releases/tag/v1.2.0) · 2026-12-28

### 🧠 New models

| Family | What it learns |
| --- | --- |
| Deep ANFIS | Stacked fuzzy layers trained end to end |
| K-means ANFIS | Gaussian rules and a rule count selected on validation data |
| RLS ANFIS | Online updates to linear consequents with `partial_fit` |

All three families support classification and multi-output regression.

### 🔧 Fixes and improvements

- Restored loading of 1.1.0 pickles affected by the rule strength lookup error. Thanks to @inferesu and @Favou23 for [#1](https://github.com/thieu1995/X-ANFIS/issues/1), [#2](https://github.com/thieu1995/X-ANFIS/issues/2) and [PR #3](https://github.com/thieu1995/X-ANFIS/pull/3).
- Classic ANFIS fits consequents on all training rows. Early stopping restores the best weights.
- Added explicit `validation_data`, repeatable seeded fits and isolated MEALPY thread and process evaluations.
- Fixed label handling, membership functions, Yeo–Johnson scaling and scikit-learn cloning.
- Expanded PerMetrics evaluation and cross-validation scoring. CI covers Python 3.8–3.15.

### 📦 Upgrading

- Requires Python 3.8+, MEALPY 3.1.0+ and PerMetrics 2.2.0+.
- **Binary classification** now returns two probability columns in `classes_` order. Use `predict_proba(X)[:, 1]` for the second class.

## [1.1.0](https://github.com/thieu1995/X-ANFIS/releases/tag/v1.1.0) · 2025-06-07

- Updated MEALPY to 3.0.2 and PerMetrics to 2.0.0.
- Fixed training loss tracking and device selection for classic and gradient models.
- Moved Bio bounds, execution mode, workers and termination settings to the constructor.
- Refreshed examples, package metadata and release workflows.

## [1.0.0](https://github.com/thieu1995/X-ANFIS/releases/tag/v1.0.0)

- Introduced classic, gradient and bio-inspired ANFIS classifiers and regressors.
- Added membership functions, preprocessing, metrics, examples, tests and PyPI publishing.
