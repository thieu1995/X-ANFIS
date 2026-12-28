# Changelog

## [1.2.1](https://github.com/thieu1995/X-ANFIS/releases/tag/v1.2.1) · 2026-12-28

- 🔎 **scikit-learn** — Tested all 12 estimators with pipelines and grid search. Added nested cross-validation examples for Deep and Bio ANFIS.
- 🧪 **Data** — Added training, validation and test splits, validation routing, DataFrame column checks and per-feature power transforms.
- ⚙️ **Training** — Isolated seeded PyTorch fits and exposed the effective MEALPY mode and worker count.
- 📚 **Guides** — Added short examples for all six families and restored access to earlier documentation.
- 📄 **License** — Adopted MIT for 1.2.1. Earlier releases retain their original licenses.

**Upgrading regressors** — New fits preserve the shape of the target. For column predictions, pass `y.reshape(-1, 1)`. Existing saved models keep their previous output shape until refit.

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
