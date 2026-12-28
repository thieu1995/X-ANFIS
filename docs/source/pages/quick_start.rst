📦 Quick start
==============

Use Python 3.8 or later. X-ANFIS 1.2 requires MEALPY 3.1.0 or
later and PerMetrics 2.2.0 or later. Install the
`published package <https://pypi.org/project/xanfis/>`_ with pip.

.. code-block:: console

   $ python -m pip install --upgrade xanfis

To run the 1.2.1 development examples, check out the development branch and install it in editable mode.

.. code-block:: console

   $ git clone --branch dev/1.2.1 https://github.com/thieu1995/X-ANFIS.git
   $ cd X-ANFIS
   $ python -m pip install -e ".[dev]"
   $ python -m examples.exam_sklearn_deep_bio_classification
   $ python -m examples.exam_sklearn_deep_bio_regression

🧪 Classification on Iris
-------------------------

Keep test rows separate until final evaluation. Fitting the scaler on training
rows only also keeps validation statistics out of training. This example uses a
60/20/20 stratified split.

.. literalinclude:: ../../../examples/exam_gradient_anfis_multi_class_classification.py
   :language: python
   :start-at: from sklearn.datasets

📈 Regression in original units
--------------------------------

The regression example converts predictions back to the original target scale
before calculating errors.

.. literalinclude:: ../../../examples/exam_classic_anfis_regression.py
   :language: python
   :start-at: from sklearn.datasets

💾 Saving and loading models
------------------------------

Pass a full ``.pkl`` path or a directory and filename. Assign the result of
``load_model`` to a variable. It returns a new estimator. Only load pickles from
a trusted source. Save fitted preprocessing steps separately if needed.

.. literalinclude:: ../../../examples/exam_save_load.py
   :language: python
   :start-at: from pathlib

Version 1.2 can recover 1.1.0 files that fail with
``AttributeError: 'CustomANFIS' object has no attribute '__get_strength_by_prod'``
or the corresponding ``mean`` or ``blend`` errors. Keep the original file and
check predictions on known inputs before saving a new copy. Dependency versions,
custom layers and changes to membership functions can affect compatibility.

🛠 Local checks
---------------

Run these commands at the repository root.

.. code-block:: console

   $ python -m pip install -r docs/requirements.txt build twine
   $ python -m pytest -q
   $ python -m flake8 xanfis tests examples
   $ python -m sphinx -W -b html docs/source docs/build/html
   $ python -m build
   $ python -m twine check --strict dist/*
