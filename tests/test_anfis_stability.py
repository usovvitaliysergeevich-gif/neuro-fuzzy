"""Regression tests: ANFIS Gaussian width stability and gradient clipping."""
from __future__ import annotations

import numpy as np

from app.neuro_fuzzy_service.core.metrics import r2_score
from app.neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from app.neuro_fuzzy_service.matrix_impl.fuzzification import FuzzificationLayer


def test_zero_gradient_does_not_shrink_sigma():
    layer = FuzzificationLayer(input_dim=2, nodes_per_input=2)
    layer.c[:] = np.array([[-0.5, 0.5], [-0.5, 0.5]])
    layer.sigma[:] = np.array([[0.8, 1.2], [0.6, 1.0]])
    before = layer.sigma.copy()

    x = np.array([[0.1, -0.2], [0.4, 0.3]])
    layer.backward(x, np.zeros((2, 4)), lr=0.05)

    np.testing.assert_allclose(layer.sigma, before, rtol=0, atol=0)


def test_sigma_does_not_collapse_on_unscaled_targets():
    rows = [[i * 0.5, (i % 5) + 1, 2 * (i * 0.5) + 3 * ((i % 5) + 1)] for i in range(1, 31)]
    data = np.asarray(rows, dtype=float)
    X_raw, y_all = data[:, :2], data[:, 2:3]

    rng = np.random.default_rng(17)
    idx = rng.permutation(len(X_raw))
    X_train, y_train = X_raw[idx[:21]], y_all[idx[:21]]
    X_test, y_test = X_raw[idx[25:]], y_all[idx[25:]]

    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)
    X_train_s = (X_train - mean) / scale
    X_test_s = (X_test - mean) / scale

    np.random.seed(17)
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=3, output_dim=1)
    for _ in range(250):
        pred = net.forward(X_train_s)
        net.backward(X_train_s, pred - y_train, lr=0.05)

    assert np.all(net.fuzz.sigma >= FuzzificationLayer.MIN_SIGMA)
    test_pred = net.forward(X_test_s)
    assert np.all(np.isfinite(test_pred))
    assert r2_score(y_test, test_pred) > 0.65

    # Predictions for distinct points must be meaningfully distinct (no constant collapse).
    probe = (np.array([[5.0, 2.0], [10.0, 3.0]]) - mean) / scale
    probe_pred = net.forward(probe).reshape(-1)
    assert probe_pred[1] - probe_pred[0] > 8.0
