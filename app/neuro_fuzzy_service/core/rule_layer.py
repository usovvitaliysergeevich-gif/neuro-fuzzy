import itertools
import numpy as np
from .layer import Layer

class RuleLayer(Layer):
    """Layer 2 of ANFIS: Cartesian combinations of membership functions.

    Each rule selects exactly one membership function for every input feature.
    With M functions per feature and N features, the layer has M**N rules.
    """
    def __init__(self, input_dim: int, nodes_per_input: int):
        if input_dim < 1 or nodes_per_input < 1:
            raise ValueError("input_dim and nodes_per_input must be positive")
        self.input_dim = input_dim
        self.nodes_per_input = nodes_per_input
        self.n_rules = nodes_per_input ** input_dim
        self.n_nodes = input_dim * nodes_per_input
        self.rule_indices = np.asarray(
            list(itertools.product(range(nodes_per_input), repeat=input_dim)),
            dtype=int,
        )

    def forward(self, mu: np.ndarray) -> np.ndarray:
        mu = np.asarray(mu, dtype=float)
        if mu.ndim != 2 or mu.shape[1] != self.n_nodes:
            raise ValueError(f"mu must have shape (batch, {self.n_nodes})")
        mu_3d = mu.reshape(mu.shape[0], self.input_dim, self.nodes_per_input)
        selected = mu_3d[:, np.arange(self.input_dim)[None, :], self.rule_indices]
        return np.clip(np.prod(selected, axis=2), 1e-10, None)

    def backward(self, mu: np.ndarray, grad_w: np.ndarray) -> np.ndarray:
        mu = np.asarray(mu, dtype=float)
        grad_w = np.asarray(grad_w, dtype=float)
        batch = mu.shape[0]
        if mu.shape != (batch, self.n_nodes):
            raise ValueError(f"mu must have shape (batch, {self.n_nodes})")
        if grad_w.shape != (batch, self.n_rules):
            raise ValueError(f"grad_w must have shape (batch, {self.n_rules})")

        mu_3d = mu.reshape(batch, self.input_dim, self.nodes_per_input)
        grad_mu = np.zeros_like(mu_3d)
        for rule_idx, combination in enumerate(self.rule_indices):
            for feature, node in enumerate(combination):
                other_features = [f for f in range(self.input_dim) if f != feature]
                if other_features:
                    other_product = np.prod(
                        mu_3d[:, other_features, self.rule_indices[rule_idx, other_features]],
                        axis=1,
                    )
                else:
                    other_product = np.ones(batch)
                grad_mu[:, feature, node] += grad_w[:, rule_idx] * other_product
        return grad_mu.reshape(batch, self.n_nodes)
