📦 Quick start
==============

Use Python 3.8 or later. The 1.2 development series requires MEALPY 3.1.0 or
later and PerMetrics 2.2.0 or later. Install the
`published package <https://pypi.org/project/xanfis/>`_ with pip.

.. code-block:: console

   $ python -m pip install xanfis

For the new estimators and examples before release, install the development branch.

.. code-block:: console

   $ git clone --branch dev/1.2.0 https://github.com/thieu1995/X-ANFIS.git
   $ cd X-ANFIS
   $ python -m pip install -e ".[dev]"
   $ python -m examples.exam_gradient_anfis_multi_class_classification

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
