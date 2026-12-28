# X-ANFIS: Adaptive Neuro-Fuzzy Models for Classification and Regression

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/X-ANFIS)](https://github.com/thieu1995/X-ANFIS/releases)
[![Wheel](https://img.shields.io/pypi/wheel/xanfis.svg)](https://pypi.org/project/xanfis/)
[![PyPI version](https://img.shields.io/pypi/v/xanfis.svg)](https://pypi.org/project/xanfis/)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/xanfis.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/xanfis.svg)
[![Downloads](https://static.pepy.tech/badge/xanfis)](https://pepy.tech/projects/xanfis)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/X-ANFIS/actions/workflows/publish-package.yaml/badge.svg)](https://github.com/thieu1995/X-ANFIS/actions/workflows/publish-package.yaml)
[![Documentation Status](https://app.readthedocs.org/projects/x-anfis/badge/?version=latest)](https://x-anfis.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.28802531-blue)](https://doi.org/10.6084/m9.figshare.28802531)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/thieu1995/X-ANFIS/blob/main/LICENSE)

---

**X-ANFIS** is a Python library offering a powerful and extensible implementation of Adaptive Neuro-Fuzzy Inference System (ANFIS) 
using **PyTorch** and **Scikit-Learn**. The library is written with object-oriented principles and modular architecture, 
enabling easy customization, integration, and experimentation. It supports the following approaches.

- 🔧 **Classic ANFIS** (Hybrid: Gradient Descent + Least Squares)
- 🌊 **Gradient-based ANFIS** (Fully differentiable training)
- 🧠 **Bio-inspired ANFIS** (Metaheuristics + Least Squares)
- 🧱 **Deep ANFIS** (Stacked fuzzy layers trained end to end)
- 🎯 **K-means ANFIS** (Cluster initialization and rule selection on validation data)
- 🔄 **Online ANFIS** (Recursive least squares with `partial_fit`)

## ✨ Key Features

- Modular, object-oriented design for ease of extension.
- **Scikit-Learn API:** `.fit()`, `.predict()`, `.score()` and compatible with `GridSearchCV`, `Pipeline`, etc.
- Wide range of Gradient-based training optimizers: `SGD`, `Adam`, `RMSprop`, `Adagrad`, `AdamW`, ...
- Wide range of Bio-inspired optimizers: `GA`, `PSO`, `ACO`, `WOA`, `BA`, `FFA`, `CSA`, `GWO`, `ABC`, `DE`, ...
- Rich membership functions: `Triangular`, `Gaussian`, `Bell`, ...
- PerMetrics 2.2 evaluation for labels, probabilities and regression outputs.
- Reproducible splits and training with `seed`, plus explicit `validation_data` for pre-split data.

## 🧠 Model Zoo

| Model Class                               | Training Method     | Type                        |
|-------------------------------------------|---------------------|-----------------------------|
| `AnfisRegressor`, `AnfisClassifier`       | Classic Hybrid      | Regression / Classification |
| `GdAnfisRegressor`, `GdAnfisClassifier`   | Gradient-based      | Regression / Classification |
| `BioAnfisRegressor`, `BioAnfisClassifier` | Metaheuristic-based | Regression / Classification |
| `DeepAnfisRegressor`, `DeepAnfisClassifier` | Stacked ANFIS | Regression / Classification |
| `KMeansAnfisRegressor`, `KMeansAnfisClassifier` | Rule selection | Regression / Classification |
| `RlsAnfisRegressor`, `RlsAnfisClassifier` | Online least squares | Regression / Classification |


## 📌 Citation

Please include these citations if you plan to use this library:

```bibtex
@software{thieu20250414,
  author  = {Nguyen Van Thieu},
  title   = {X-ANFIS: An Extensible and Cross-Learning ANFIS Framework for Machine Learning Tasks},
  month   = June,
  year    = 2025,
  doi     = {10.6084/m9.figshare.28802531},
  url     = {https://github.com/thieu1995/X-ANFIS}
}

@article{van2023mealpy,
  title   = {MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author  = {Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal = {Journal of Systems Architecture},
  year    = {2023},
  publisher = {Elsevier},
  doi     = {10.1016/j.sysarc.2023.102871}
}
```

## 📦 Installation

X-ANFIS 1.2 requires Python 3.8+, MEALPY 3.1.0+ and PerMetrics 2.2.0+.

Install or upgrade X-ANFIS with pip.

```bash
python -m pip install --upgrade xanfis
```

## 🧪 Quick start

### Train, validate and test on Iris

This example reserves 20% of the rows for the final test and 20% for early
stopping. Fit the scaler on the training rows only. X-ANFIS classifiers accept
the original class labels.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xanfis import GdAnfisClassifier

X, y = load_iris(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)
scale = StandardScaler().fit(X_train)
model = GdAnfisClassifier(num_rules=5, epochs=30, optim_params={"lr": 0.01}, seed=42, verbose=False)
model.fit(scale.transform(X_train), y_train, validation_data=(scale.transform(X_val), y_val))
pred = model.predict(scale.transform(X_test))
print(model.evaluate(y_test, pred, ["AS", "F1S"]))
```

`predict_proba(X)` returns one column per entry in `model.classes_`. For binary
classification, use `model.predict_proba(X)[:, 1]` for the second class.

### Compare classifiers with cross-validation

Each pipeline fits its own scaler on each training fold. The validation fold
scores the model, so these examples disable internal validation.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xanfis import (AnfisClassifier, BioAnfisClassifier, DeepAnfisClassifier,
                    KMeansAnfisClassifier, RlsAnfisClassifier)

X, y = load_iris(return_X_y=True)
cv = StratifiedKFold(3, shuffle=True, random_state=42)
for model in [
    AnfisClassifier(epochs=5, valid_rate=None, verbose=False),
    DeepAnfisClassifier(hidden_dims=(6, 3), epochs=15, valid_rate=None, verbose=False),
    BioAnfisClassifier(optim="OriginalGWO", optim_params={"epoch": 3, "pop_size": 8}, verbose=False),
    KMeansAnfisClassifier(rule_counts=(3,), valid_rate=None),
    RlsAnfisClassifier(num_rules=3),
]:
    pipe = make_pipeline(StandardScaler(), model)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", error_score="raise")
    print(type(model).__name__, scores.mean())
```

### Predict continuous targets

Use the same pipeline pattern for regression. `TransformedTargetRegressor` scales
the training targets and converts predictions back to the original units.

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xanfis import (AnfisRegressor, BioAnfisRegressor, DeepAnfisRegressor,
                    GdAnfisRegressor, KMeansAnfisRegressor, RlsAnfisRegressor)

X, y = load_diabetes(return_X_y=True, scaled=False)
cv = KFold(3, shuffle=True, random_state=42)
for model in [
    AnfisRegressor(epochs=5, reg_lambda=0.1, valid_rate=None, verbose=False),
    GdAnfisRegressor(epochs=10, valid_rate=None, verbose=False),
    DeepAnfisRegressor(hidden_dims=(6, 3), epochs=10, valid_rate=None, verbose=False),
    BioAnfisRegressor(optim="OriginalGWO", optim_params={"epoch": 3, "pop_size": 8}, verbose=False),
    KMeansAnfisRegressor(rule_counts=(3,), valid_rate=None),
    RlsAnfisRegressor(num_rules=3),
]:
    pipe = make_pipeline(StandardScaler(), model)
    reg = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    scores = cross_val_score(reg, X, y, cv=cv, scoring="neg_mean_absolute_error", error_score="raise")
    print(type(model).__name__, "MAE", -scores.mean())
```

For more examples, see [Deep and Bio model selection](https://github.com/thieu1995/X-ANFIS/blob/main/examples/exam_sklearn_deep_bio_classification.py),
[online updates with `partial_fit`](https://github.com/thieu1995/X-ANFIS/blob/main/examples/exam_rls_anfis.py)
and the [scikit-learn guide](https://x-anfis.readthedocs.io/en/stable/pages/sklearn.html).

## 💬 Contributing

We welcome contributions to X-ANFIS! If you have suggestions, improvements, or bug fixes, feel free to fork 
the repository, create a pull request, or open an issue.

X-ANFIS allows for customization at various levels, including:

* Membership Functions: You can define custom membership functions to fit your problem requirements.

* Learning Strategies: Easily switch between gradient-based or bio-inspired algorithms for training.

* Model Components: Customize the architecture of the ANFIS model, including the number of input and output nodes, 
output activation function, number of rules, and rule strengths, L2 regularization, training methods.


## 📞 Community & Support

- 📖 [Official Source Code](https://github.com/thieu1995/X-ANFIS)
- 📖 [Official Releases](https://pypi.org/project/xanfis/)
- 📖 [Official Docs](https://x-anfis.readthedocs.io/)
- 💬 [Telegram Chat](https://t.me/+fRVCJGuGJg1mNDg1)
- 🐛 [Report Issues](https://github.com/thieu1995/X-ANFIS/issues)
- 🔄 [Changelog](https://github.com/thieu1995/X-ANFIS/blob/main/ChangeLog.md)


## 🧩 Related Projects

Explore other projects by the author:

- 🔧 [MEALPY](https://github.com/thieu1995/mealpy)
- 🔍 [Metaheuristics](https://github.com/thieu1995/metaheuristics)
- 🧪 [Permetrics](https://github.com/thieu1995/permetrics)
- 📦 [Opfunu](https://github.com/thieu1995/opfunu)
- 🔬 [PFEvaluator](https://github.com/thieu1995/pfevaluator)
- 🧠 [IntelELM](https://github.com/thieu1995/IntelELM)
- 🔥 [Reflame](https://github.com/thieu1995/reflame)
- 🧭 [MetaCluster](https://github.com/thieu1995/MetaCluster)
- 🧠 [Enoppy](https://github.com/thieu1995/enoppy)
- 🤖 [AIIR Team](https://github.com/aiir-team)

---

Developed by [Thieu](mailto:nguyenthieu2102@gmail.com?Subject=XANFIS_QUESTIONS) · [MIT License](https://github.com/thieu1995/X-ANFIS/blob/main/LICENSE)
