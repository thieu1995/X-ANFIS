# Version 1.2.0 (unreleased)

The development version is `1.2.0.dev0`. These changes apply to the
`dev/1.2.0` branch.

## 🧱 New estimators

- `DeepAnfisClassifier` and `DeepAnfisRegressor` stack independently
  parameterized ANFIS blocks. Each entry in `hidden_dims` adds a hidden
  block with tanh output. Backpropagation updates all blocks together.
- `KMeansAnfisClassifier` and `KMeansAnfisRegressor` initialize Gaussian
  rules from training clusters and solve linear consequents by ridge
  regression or pseudoinverse. Validation selects the smallest rule count
  attaining the best loss. Inspect `num_rules_` and `validation_losses_`.
- `RlsAnfisClassifier` and `RlsAnfisRegressor` support incremental
  `partial_fit` with fixed premises, a positive ridge penalty and optional
  exponential forgetting. Use `fit` to reset. Declare all labels via
  `classes` on the first batch if it lacks any classes.

## 🔧 Training and prediction fixes

- Classic training now solves consequents over all training rows before
  the first gradient step and after each epoch. Previous releases retained
  coefficients estimated from the last mini-batch.
- Binary least squares uses signed targets. Cross-entropy losses receive
  logits and classification probabilities are normalized once at prediction.
- Classifiers map string or nonconsecutive labels back to the original
  classes. Single-row predictions retain their sample dimension.
- **Migration** — Binary `predict_proba(X)` now returns shape `(n, 2)`
  in `classes_` order. Replace code expecting the old single column with
  `predict_proba(X)[:, 1]` for the second class. Regression keeps shape
  `(n, n_outputs)`. Refit models saved with older versions before using
  the new prediction and training paths.
- Fixed estimator cloning, classifier and regressor identification,
  device handling and closure-based LBFGS updates. Both `gpu` and `cuda`
  select CUDA when available. `device_` records the resolved device.
- Stabilized normalization of product strengths and added equal weights
  when no rule fires. Fixed the missing Bell membership, custom membership
  construction, negative widths and unordered breakpoints.
- Fixed Yeo–Johnson transformation and inversion, transformer cloning,
  `split_train_test(inplace=False)` mutation and multi-output CSV export.
- Preserved single-row sample dimensions during preprocessing. Encoders
  report unseen labels with a ValueError. Corrected hinge predictions for
  scores outside the unit interval and reject mismatched parameter bounds.

## 🎲 Reproducibility and validation

- Seeded fits restart network initialization and use a separate generator
  for batch order. Zero is a valid seed. The original PyTorch generator
  state is restored after seeded fits. External splits require their own seed.
- Classic, gradient, deep, bio-inspired and K-means estimators accept
  `fit(X, y, validation_data=(X_valid, y_valid))`. The pair overrides the
  internal validation split. Classification splits are stratified.
- `valid_rate=None` or `0` disables the internal holdout. Searching multiple
  rule counts requires validation data. No estimator requires a test set.
- Early stopping counts plateaus and improvements within `epsilon` against
  patience, restores the best weights and records `best_epoch_` and `loss_valid`.

## ⚙️ MEALPY and PerMetrics

- MEALPY now requires version 3.1.0 or later. Each parallel evaluation
  uses private network parameters, including when PyTorch shares storage
  between processes. Sequential modes are `single` and `swarm`.
  Parallel modes are `thread` and `process`. Invalid bounds, worker counts,
  task objectives and unsupported parallel configurations fail early.
- Bio estimators accept optional validation fitness, preserve caller-owned
  optimizer settings and expose `fitness_history_`. Without validation,
  fitness is computed on the training partition as in 1.1.
- PerMetrics 2.2.0 or later supplies regression and classification metric
  registries. Evaluation accepts per-metric options, including quantile,
  averaging and calibration parameters. Fitted estimators supply the feature
  count for AR2, ACOD and RSE. Examples cover BAS, APS, ECE, CEL
  and WAPE. Regression evaluation defaults to MSE and MAE for Bio models.
- Cross-validation scorers and MEALPY objectives select class labels or
  probabilities as appropriate. Scikit-learn scorers negate losses.

## 📦 Packaging, documentation and tests

- Retained Python 3.8 as the minimum. Removed obsolete NumPy and pandas
  ceilings, aligned the numerical dependency floors with PerMetrics and
  shared runtime requirements with the documentation build.
- Added a PEP 517 build definition, included requirements and examples
  in the source distribution and removed the duplicate placeholder DOI.
- Extended CI to Python 3.8–3.15 and development branches. CI runs tests,
  examples, lint, strict Sphinx builds and distribution metadata checks.
  Publication remains limited to published GitHub releases.
- Updated the API reference, training guide, installation instructions,
  badge destinations and example scripts. Examples split before scaling
  and report regression metrics in original target units.
- Added tests for repeated fits, isolated parallel optimization, validation
  partitions, custom memberships, probability metrics, serialization,
  deep gradients, rule selection and recursive/batch ridge equivalence.

---



# Version 1.1.0

### Dependencies
- Updated `mealpy` from version **3.0.1** to **3.0.2**.
- Updated `permetrics` from version **1.5.0** to **2.0.0**.
- Updated `requirements.txt` accordingly.

### Metadata and Configuration
- Updated metadata files: `CITATION.cff`, `MANIFEST.in`, and `requirements.txt`.

### Codebase Improvements
- Updated GitHub workflows.
- Refreshed example scripts and requirement files.

### Bug Fixes
- Fixed missing `loss_train` attribute in classic and gradient-based models.
- Fixed issue with device assignment (CPU/GPU) for classic and gradient-based models.

### Refactoring
- Moved parameters (`lb`, `ub`, `mode`, `n_workers`, `termination`) from the `fit()` method to the model constructor (`__init__()`) in bio-inspired models.

---------------------------------------------------------------------------------------

# Version 1.0.0

The first official release of X-ANFIS includes:

+ Add infors (CODE_OF_CONDUCT.md, MANIFEST.in, LICENSE, requirements.txt)
+ Add helpers modules (membership_family, metric_util, scaler_util, validator, preprocessor)
+ Add wrapper for different ANFIS models (BaseAnfis, BaseClassicAnfis, BaseGdAnfis, BaseBioAnfis)
+ Add wrapper for different ANFIS models (AnfisRegressor, AnfisClassifier, GdAnfisRegressor, GdAnfisClassifier, BioAnfisRegressor, BioAnfisClassifier)
+ Add publish workflow
+ Add examples and tests folders
