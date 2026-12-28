X-ANFIS documentation
=====================

.. image:: https://img.shields.io/github/v/release/thieu1995/X-ANFIS
   :target: https://github.com/thieu1995/X-ANFIS/releases

.. image:: https://img.shields.io/pypi/wheel/xanfis.svg
   :target: https://pypi.org/project/xanfis/

.. image:: https://img.shields.io/pypi/v/xanfis.svg
   :target: https://pypi.org/project/xanfis/

.. image:: https://img.shields.io/pypi/pyversions/xanfis.svg
   :target: https://www.python.org/

.. image:: https://img.shields.io/pypi/dm/xanfis.svg
   :target: https://img.shields.io/pypi/dm/xanfis.svg

.. image:: https://github.com/thieu1995/X-ANFIS/actions/workflows/publish-package.yaml/badge.svg
   :target: https://github.com/thieu1995/X-ANFIS/actions/workflows/publish-package.yaml

.. image:: https://static.pepy.tech/badge/xanfis
   :target: https://pepy.tech/projects/xanfis

.. image:: https://app.readthedocs.org/projects/x-anfis/badge/?version=latest
   :target: https://x-anfis.readthedocs.io/en/latest/?badge=latest

.. image:: https://img.shields.io/badge/Chat-on%20Telegram-blue
   :target: https://t.me/+fRVCJGuGJg1mNDg1

.. image:: https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.28802531-blue
   :target: https://doi.org/10.6084/m9.figshare.28802531

.. image:: https://img.shields.io/badge/License-MIT-blue.svg
   :target: https://github.com/thieu1995/X-ANFIS/blob/main/LICENSE


X-ANFIS provides PyTorch fuzzy inference networks with scikit-learn estimators.
Each family supports binary and multiclass classification, single-output regression
and multi-output regression.

.. list-table:: Choosing an estimator
   :header-rows: 1
   :widths: 27 38 35

   * - Family
     - What is learned
     - When to use it
   * - 🔧 Classic
     - Gradients for memberships, least squares for consequents
     - Alternate the two updates
   * - 🌊 Gradient
     - All parameters by backpropagation
     - Train a single block in mini-batches
   * - 🧠 Bio-inspired
     - MEALPY proposals and a least-squares solve
     - Search with a PerMetrics objective
   * - 🧱 Deep
     - Multiple fuzzy blocks trained together
     - Learn intermediate representations
   * - 🎯 K-means
     - Centers, widths and the number of rules
     - Choose a structure using validation loss
   * - 🔄 Online
     - Recursive updates of linear consequents
     - Process a stream without replaying older rows

.. toctree::
   :maxdepth: 2

   pages/quick_start
   pages/sklearn
   pages/training
   pages/xanfis
   pages/support

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
