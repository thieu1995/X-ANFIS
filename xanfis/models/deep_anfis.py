"""Stacked Takagi-Sugeno inference blocks trained by backpropagation."""

from numbers import Integral

from torch import nn

from xanfis.models.base_anfis import AnfisClassifierMixin, AnfisRegressorMixin, BaseGdAnfis, CustomANFIS


class BaseDeepAnfis(BaseGdAnfis):
    """Compose fuzzy layers with bounded intermediate representations.

    Each entry in hidden_dims specifies the number of outputs of an intermediate
    ANFIS block. Every block has independent premises and linear consequents.
    The final block maps the last representation to logits or regression outputs.
    """

    def __init__(self, hidden_dims=(8,), num_rules=5, mf_class="Gaussian", vanishing_strategy="blend",
                 act_output=None, reg_lambda=None, epochs=100, batch_size=16, optim="Adam", optim_params=None,
                 early_stopping=True, n_patience=10, epsilon=0.001, valid_rate=0.1,
                 seed=42, verbose=True, device=None):
        super().__init__(num_rules, mf_class, vanishing_strategy, act_output, reg_lambda,
                         epochs, batch_size, optim, optim_params, early_stopping, n_patience,
                         epsilon, valid_rate, seed, verbose, device)
        self.hidden_dims = hidden_dims

    def _make_network(self):
        if not isinstance(self.hidden_dims, (tuple, list)) or not self.hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden width")
        layers = []
        width = self.size_input
        for units in self.hidden_dims:
            if isinstance(units, bool) or not isinstance(units, Integral) or units < 1:
                raise ValueError("hidden_dims must contain positive integers")
            layers.append(CustomANFIS(width, self.num_rules, units, self.mf_class, task="regression",
                                      vanishing_strategy=self.vanishing_strategy, act_output="Tanh"))
            width = units
        layers.append(super()._make_network(width))
        # All-zero consequents would block gradients to earlier layers at initialization.
        for layer in layers:
            for rule in range(layer.num_rules):
                nn.init.xavier_uniform_(layer.coeffs[rule, :-1])
        return nn.Sequential(*layers)


class DeepAnfisClassifier(AnfisClassifierMixin, BaseDeepAnfis):
    """Stack ANFIS blocks for binary or multiclass classification."""


class DeepAnfisRegressor(AnfisRegressorMixin, BaseDeepAnfis):
    """Stack ANFIS blocks for single- or multi-output regression."""
