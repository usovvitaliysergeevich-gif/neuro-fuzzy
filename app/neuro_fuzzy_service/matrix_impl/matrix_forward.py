import itertools

import numpy as np


def matrix_forward(
    X: np.ndarray,
    c: np.ndarray,
    sigma: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    """Compute a zero-order Takagi-Sugeno ANFIS forward pass.

    The rule base is the Cartesian product of membership functions:
    for F input features and M functions per feature, there are M**F rules.
    The ordering matches ``RuleLayer`` (itertools.product).
    """
    X = np.asarray(X, dtype=float)
    c = np.asarray(c, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    p = np.asarray(p, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must have shape (batch, features)")
    if c.ndim != 2 or sigma.shape != c.shape:
        raise ValueError("c and sigma must have matching (features, nodes) shapes")
    if X.shape[1] != c.shape[0]:
        raise ValueError("X feature count must match c and sigma")
    if np.any(sigma <= 0):
        raise ValueError("sigma values must be positive")

    batch, features = X.shape
    nodes_per_feature = c.shape[1]
    if nodes_per_feature < 1:
        raise ValueError("at least one membership function is required")

    rule_indices = np.asarray(
        list(itertools.product(range(nodes_per_feature), repeat=features)),
        dtype=int,
    )
    expected_rules = nodes_per_feature ** features
    if p.ndim == 1:
        p = p.reshape(-1, 1)
    if p.ndim != 2 or p.shape[0] != expected_rules:
        raise ValueError(
            f"p must have shape ({expected_rules}, output_dim), got {p.shape}"
        )

    # Layer 1: Gaussian fuzzification, shape (batch, features, nodes).
    diff = X[:, :, np.newaxis] - c[np.newaxis, :, :]
    mu = np.exp(-0.5 * (diff / sigma[np.newaxis, :, :]) ** 2)

    # Layer 2: one membership function is selected per input in every rule.
    selected = mu[:, np.arange(features)[None, :], rule_indices]
    w = np.clip(np.prod(selected, axis=2), 1e-10, None)

    # Layer 3: normalized firing strengths.
    w_bar = w / np.sum(w, axis=1, keepdims=True)

    # Layer 4: zero-order Takagi-Sugeno consequents.
    return w_bar @ p
