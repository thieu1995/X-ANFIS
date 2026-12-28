🧠 Training and evaluation
==========================

A first-order Takagi–Sugeno block evaluates one membership per input and rule,
normalizes rule strengths, then combines linear predictions with those weights.
The classic, gradient and bio-inspired estimators each use one block. Their
internal inference steps do not introduce a second learned fuzzy representation.

For a batch of size N, D features, R rules and C outputs, the normalized weights
have shape (N, R). The least-squares design matrix has shape (N, R × (D + 1)).
Each rule owns D coefficients and one bias per output. A positive
``reg_lambda`` regularizes that solve. The gradient trainers also penalize
their trainable parameters when the penalty is positive.

Data partitions and reproducibility
-----------------------------------

See :doc:`sklearn` for runnable pipelines, grid search, validation routing
and cross-validation with target transformations.

* Keep test data out of scaling, fitting, stopping and rule selection. Use an
  outer split or cross-validation for reporting. For time series, use
  chronological splits.
* For independent observations, the internal validation split uses
  ``valid_rate`` and stratifies classification labels. Each class must have
  enough samples in each partition. Set the rate to zero or None to disable it.
  Bio defaults to training fitness. Classic, gradient and deep default to 10%
  validation and K-means to 20%.
* Pass ``validation_data=(X_valid, y_valid)`` or separate ``X_val`` and ``y_val``
  to override the internal split.
  Fit preprocessing on the training partition first and transform both held-out
  partitions with the same fitted transformer. Splitting after preprocessing
  lets validation statistics influence the training features.
* For gradient trainers, inspect ``loss_train``, ``loss_valid`` and
  ``best_epoch_``. Early stopping monitors validation loss if available,
  otherwise training loss. It counts improvements no larger than ``epsilon``
  toward patience and restores the lowest observed loss checkpoint.
* Use an integer seed from 0 through 4294967295. The default estimator seed is
  42. A fresh fit restarts the seeded initialization, split and batch order.
  ``set_seed(0)`` is valid and ``seed=None`` opts out. Seed any external split
  separately. Match versions, hardware and thread settings for comparisons.
  GPU kernels and different numerical libraries can yield different results.

🧱 Deep ANFIS
-------------

``hidden_dims=(6, 4)`` creates two hidden ANFIS blocks with bounded tanh outputs,
then a third block for the prediction. All three learn by backpropagation.
Each block has its own membership parameters. Use a membership name or class
that can be constructed for each width. Compare against a shallow baseline
on the same partitions before increasing depth.

.. literalinclude:: ../../../examples/exam_deep_anfis.py
   :language: python
   :start-at: from sklearn.datasets

🎯 Learning the rule count
--------------------------

K-means fits each candidate on training rows. Each center defines one Gaussian
rule. Widths come from within-cluster deviations with a floor relative to the
training feature scale. The smallest candidate attaining minimum validation
MSE or cross-entropy wins. The selected model retains its training-only
coefficients. To train a fixed structure, use ``rule_counts=(4,), valid_rate=None``.

.. literalinclude:: ../../../examples/exam_kmeans_anfis.py
   :language: python
   :start-at: from sklearn.datasets

🔄 Streaming updates
--------------------

RLS fixes the initial membership functions and updates the linear consequents.
``fit`` starts a new stream. ``partial_fit`` retains the inverse information
matrix, whose storage grows quadratically with R × (D + 1). Keep feature
scaling fixed. Supply all possible labels as ``classes`` on the first
classification batch if some are absent. A forgetting factor below one
discounts earlier rows. Very small values can make long recursions unstable.

.. literalinclude:: ../../../examples/exam_rls_anfis.py
   :language: python
   :start-at: import numpy

⚙️ MEALPY execution
-------------------

Use a MEALPY class name such as ``OriginalGWO`` or an optimizer instance.
Bounds may be scalar or one value per trainable premise parameter.
The least-squares solve uses only training rows for every candidate.
When validation data is available, candidate fitness is computed there.
``fitness_history_`` stores the global best objective per epoch. Higher is
better for metrics such as BAS and lower is better for CEL or MSE.

* ``single`` evaluates sequentially and may update the population immediately.
* ``swarm`` evaluates a generation sequentially with deferred updates.
* ``thread`` and ``process`` evaluate candidates in parallel with isolated
  model parameters. Use a parallelizable optimizer and at least two workers.
  The thread limit is the smaller of 32 and CPU count plus four. The process
  limit is the smaller of 61 and CPU count minus one. The default is four
  workers capped at the mode's limit. Guard the entry
  point with ``if __name__ == "__main__"`` and use importable membership
  classes when spawning processes.

Compare synchronous runs with ``swarm``. Different update schedules need not
produce identical trajectories. Limit numerical library threads per worker
to avoid oversubscribing CPUs. A time-based termination limit also changes
the number of evaluations across runs.

Inspect ``mode_`` and ``n_workers_`` on the fitted estimator. Leave ``n_workers``
unset for both sequential modes.

.. literalinclude:: ../../../examples/exam_bio_execution.py
   :language: python
   :start-at: from sklearn.datasets

The following example uses a separate validation set for candidate fitness.

.. literalinclude:: ../../../examples/exam_bio_anfis_multi_class_classification.py
   :language: python
   :start-at: from sklearn.datasets

📊 PerMetrics
-------------

Classification probabilities have one column per entry of ``classes_``, including
two columns for binary problems. Use ``predict`` for label metrics and
``predict_proba`` for calibration, ranking or probability losses. Regression
predictions match the training target shape, either (N,) or (N, C).

.. code-block:: python

   scores = model.evaluate(y_test, model.predict(X_test), {"F1S": {"average": "macro"}, "BAS": {}})
   calibration = model.evaluate(y_test, model.predict_proba(X_test), {"ECE": {"n_bins": 10}, "CEL": {}})

Use ``RegressionMetric.SUPPORT`` and ``ClassificationMetric.SUPPORT`` from
PerMetrics for registered names. Parameterized metrics accept a dictionary,
for example ``{"MPL": {"alpha": 0.9}, "AR2": {"X_shape": X_test.shape}}``.
MEALPY objectives exclude metrics without a min/max direction and per-sample
regression errors. Multi-output objectives are averaged. The scikit-learn
adapter ``get_metric_sklearn`` negates losses to follow the higher-is-better
scorer convention.
