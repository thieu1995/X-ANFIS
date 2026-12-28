🔎 scikit-learn workflows
=========================

.. note::

   This development guide covers changes since 1.2.0. To run these examples,
   check out ``dev/1.2.1`` and use ``python -m pip install -e ".[dev]"`` in the
   repository root. The published 1.2.0 package supports grid search and
   cross-validation. It uses ``validation_data`` for explicit validation.

All six ANFIS families work as the final step of a scikit-learn pipeline.
Use a held-out test set for the final estimate. Choose one of these workflows
for the remaining rows.

* Use **grid search** for hyperparameters such as the rule count.
* Use **explicit validation** to stop training, compare K-means rule counts
  or evaluate MEALPY candidates on a separate partition.
* Use **cross-validation** to evaluate a fixed pipeline. If you also tune
  parameters, keep the test set separate or evaluate the search in an outer CV.

Preparing inputs
----------------

Use a dense, finite numeric matrix with one row per sample. For a single
feature use ``X.reshape(-1, 1)``. Fit and predict with the same DataFrame column
names and order. The fitted estimator records ``n_features_in_`` and, for
string column names, ``feature_names_in_``. Use a ``ColumnTransformer`` to impute
missing values and encode categories before ANFIS. This pipeline processes
two numeric columns and one categorical column.

.. code-block:: python

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xanfis import DataTransformer, GdAnfisClassifier

    columns = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(), DataTransformer("standard")), ["height", "width"]),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["material"]),
    ], sparse_threshold=0)
    pipe = make_pipeline(columns, GdAnfisClassifier(valid_rate=None, seed=42, verbose=False))

``DataTransformer`` fits its steps in order. Supply a string or a tuple such as
``("yeo-johnson", "standard")``. Box-Cox needs strictly positive values.
The two power transforms learn a separate exponent for each feature.
Use ``fit_transform`` on training data and reuse ``transform`` on held-out data.
``inverse_transform`` reverses the sequence. Use ``.set_output(transform="pandas")``
to keep column labels. Save the entire fitted pipeline to preserve preprocessing.

Use a 1D vector of original class labels, including strings, with scikit-learn
splitters and scorers. ``predict_proba`` follows ``classes_`` order. For regression,
a new fit preserves the shape of the target. An input vector gives a vector of
predictions, while a matrix gives a matrix, including a single-column matrix.
Models loaded from 1.2.0 and earlier keep their matrix predictions until refit.

Grid search on a pipeline
-------------------------

The scaler learns from each training fold separately. Here the fold provides
validation, so ``valid_rate=None`` keeps every training row. Grid search refits
the selected pipeline on the full development set. Use ``step__parameter``
for each grid entry. For MEALPY, pass whole dictionaries as grid values,
for example ``{"model__optim_params": [{"epoch": 5, "pop_size": 10}]}``.
For K-means, use ``{"model__rule_counts": [(2,), (4,)]}`` with
``valid_rate=None`` to let CV choose between fixed structures.

.. literalinclude:: ../../../examples/exam_sklearn_grid_search.py
   :language: python
   :start-at: from sklearn.datasets

Comparing Deep and Bio ANFIS
-----------------------------

Use the same folds and scoring function for all candidates. A list of
dictionaries lets each family use its own search space. Each dictionary
replaces the pipeline's ``model`` step before setting that model's parameters.
The same approach works for all six classifier and regressor families.

.. list-table:: Parameters for a pipeline step named model
   :header-rows: 1
   :widths: 24 76

   * - Family
     - Example grid keys
   * - Classic
     - ``model__num_rules``, ``model__reg_lambda``
   * - Gradient
     - ``model__batch_size``, ``model__optim_params``
   * - Deep
     - ``model__hidden_dims``, ``model__num_rules``
   * - Bio
     - ``model__optim``, ``model__optim_params``, ``model__num_rules``
   * - K-means
     - ``model__rule_counts``, ``model__width_floor``
   * - RLS
     - ``model__forgetting_factor``, ``model__reg_lambda``

In the next two examples, each outer fold runs a new grid search. Inner
folds select the family and its parameters. The outer folds evaluate that
selection procedure. Finally, the search refits on the full development
set before scoring the held-out test set. The small training budgets keep
the examples fast. Scores can vary with the installed numerical libraries.

Classification with stratified folds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Deep candidates vary their hidden layer widths. The Bio candidates
vary the number of rules. MEALPY minimizes cross-entropy during training,
while grid search compares all candidates by classification accuracy.

.. literalinclude:: ../../../examples/exam_sklearn_deep_bio_classification.py
   :language: python
   :start-at: from sklearn.datasets

Regression with out-of-fold predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Here ``TransformedTargetRegressor`` wraps the pipeline inside the search,
so parameter names start with ``regressor__model__``. Each inner training
fold fits both scalers, and the reported MAE uses the original target units.
The Bio grid varies the MEALPY budget using complete parameter dictionaries.

.. literalinclude:: ../../../examples/exam_sklearn_deep_bio_regression.py
   :language: python
   :start-at: from sklearn.compose

Explicit training, validation and test sets
-------------------------------------------

``Data.split_train_valid_test`` takes validation and test fractions relative to
the full dataset. Both default to 0.2. Use ``shuffle=False`` without stratification
to preserve chronological order. For grouped observations use group-aware
splitters. Inspect ``n_train_samples_`` and ``n_validation_samples_`` after fitting.
RLS consumes every supplied row in order and uses external evaluation.

If a pipeline scales all input before the estimator's internal split, the
scaler sees the internal validation rows. For isolated validation, split first.
On scikit-learn 1.6+, enable metadata routing and pass ``X_val`` separately so
the pipeline transforms it. Only features go through the scaler. On older
versions, transform validation features manually with the fitted training
scaler. Passing an arbitrary ``validation_data`` tuple to the final step
does not apply the preceding transformers to its contents.

.. literalinclude:: ../../../examples/exam_sklearn_validation.py
   :language: python
   :start-at: from inspect

Cross-validation and target scaling
------------------------------------

``TransformedTargetRegressor`` fits the target scaler inside each fold and
returns predictions in original units. The keys starting with ``test_`` in
``cross_validate`` refer to held-out **folds** of the development set.
The independent test set is used only at the end. Use ``cross_val_predict``
for out-of-fold predictions, or ``method="predict_proba"`` for probabilities.
Choose ``TimeSeriesSplit`` for ordered observations and disable random internal
validation when doing time-based evaluation.

.. literalinclude:: ../../../examples/exam_sklearn_cross_validation.py
   :language: python
   :start-at: from sklearn.compose

Reproducibility and parallel jobs
----------------------------------

Set ``random_state`` on the split and shuffled CV splitter, and ``seed`` on
the estimator. These control different random draws. Use ``set_seed(0)`` or
``set_params(seed=0)`` to change the next fit. In RLS, call ``fit`` to start
a new stream. Repeated ``partial_fit`` calls update the same model.

Choose one level of parallelism. Use ``GridSearchCV(n_jobs=2)`` with
``mode="single"`` or ``"swarm"`` for independent fits in worker processes.
For parallel MEALPY fitness evaluation, use ``n_jobs=1`` and choose
``mode="thread"`` or ``"process"`` on the estimator. See :doc:`training`
for worker limits and a runnable example. Seeded PyTorch fits sharing a
process serialize their random state changes to avoid interfering with one another.
