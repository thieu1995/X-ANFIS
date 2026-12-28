"""Estimate Gaussian fuzzy rules from clusters, then fit linear consequents."""

from numbers import Integral

import numpy as np
import torch
from sklearn.cluster import KMeans

from xanfis.models.base_anfis import AnfisClassifierMixin, AnfisRegressorMixin, BaseAnfis, CustomANFIS, _seeded, _validation_pair


class BaseKMeansAnfis(BaseAnfis):
    """Learn a rule base from training features and choose its size on validation data.

    Parameters
    ----------
    rule_counts : tuple of int
        Candidate numbers of rules, one per cluster. Use a single value without validation.
    width_floor : float
        Minimum Gaussian width as a fraction of each feature's training standard deviation.
    reg_lambda : float
        Ridge penalty for the linear consequents. Zero uses a pseudoinverse.
    valid_rate : float or None
        Fraction reserved for selection unless an explicit validation set is provided.
    seed : int or None
        Random state for splitting and K-means initialization.
    """

    def __init__(self, rule_counts=(2, 4, 8), width_floor=0.25, reg_lambda=0.001, valid_rate=0.2, seed=42):
        super().__init__(None, "Gaussian", reg_lambda=reg_lambda, seed=seed)
        self.rule_counts = rule_counts
        self.width_floor = width_floor
        self.valid_rate = valid_rate

    def _candidates(self, X):
        if not isinstance(self.rule_counts, (list, tuple)) or not self.rule_counts:
            raise ValueError("rule_counts must be a non-empty sequence of positive integers")
        if any(isinstance(k, bool) or not isinstance(k, Integral) or k < 1 for k in self.rule_counts):
            raise ValueError("rule_counts must contain positive integers")
        counts = sorted(set(self.rule_counts))
        distinct = len(np.unique(X.numpy(), axis=0))
        if counts[-1] > distinct:
            raise ValueError(f"rule_counts cannot exceed the number of distinct training rows ({distinct} samples)")
        if len(counts) > 1 and not self.valid_mode:
            raise ValueError("Selecting among rule counts requires validation data")
        if not np.isfinite(self.width_floor) or self.width_floor <= 0:
            raise ValueError("width_floor must be positive and finite")
        return counts

    def _candidate(self, X, y, count):
        clusters = KMeans(n_clusters=count, n_init=10, random_state=self.seed).fit(X.numpy())
        network = CustomANFIS(self.size_input, count, self.size_output, "Gaussian",
                              task=self.task, act_output="Identity", reg_lambda=self.reg_lambda)
        minimum = (self.width_floor * X.std(dim=0, unbiased=False)).clamp_min(1e-6)
        for i, membership in enumerate(network.memberships):
            rows = X[clusters.labels_ == i]
            membership.centers.copy_(torch.from_numpy(clusters.cluster_centers_[i]))
            membership.widths.copy_(torch.maximum(rows.std(dim=0, unbiased=False), minimum))
        network.update_output_weights_by_least_squares(X, y)
        return network.eval()

    @torch.no_grad()
    def fit(self, X, y, validation_data=None, *, X_val=None, y_val=None):
        """Keep the smallest rule count attaining the minimum validation loss.

        The fitted estimator exposes ``num_rules_`` and a mapping ``validation_losses_``
        from candidate counts to losses. Supply validation_data or separate X_val
        and y_val to override valid_rate. Validation rows never enter the solve.
        """
        self.__dict__.pop("is_fitted_", None)
        validation_data = _validation_pair(validation_data, X_val, y_val)
        self.device_ = "cpu"
        with _seeded(self.seed):
            train, valid = self._split(X, y, validation_data)
            counts = self._candidates(train[0])
            self.validation_losses_ = {}
            best = float("inf")
            criterion = self._criterion()
            for count in counts:
                candidate = self._candidate(*train, count)
                loss = 0.0
                if self.valid_mode:
                    loss = criterion(candidate(valid[0]), valid[1]).item()
                    self.validation_losses_[count] = loss
                if not np.isfinite(loss):
                    raise FloatingPointError("Non-finite validation loss")
                if loss < best:
                    self.network, self.num_rules_, best = candidate, count, loss
            self.loss_train = [criterion(self.network(train[0]), train[1]).item()]
        self.is_fitted_ = True
        return self


class KMeansAnfisClassifier(AnfisClassifierMixin, BaseKMeansAnfis):
    """Select Gaussian rules by validation cross-entropy."""


class KMeansAnfisRegressor(AnfisRegressorMixin, BaseKMeansAnfis):
    """Select Gaussian rules by validation mean squared error."""
