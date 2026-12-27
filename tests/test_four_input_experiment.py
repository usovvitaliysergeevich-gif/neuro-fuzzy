import numpy as np

from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from neuro_fuzzy_service.matrix_impl.matrix_forward import matrix_forward


def _make_dataset():
    rng = np.random.default_rng(2026)
    x = rng.uniform(-1.0, 1.0, size=(500, 4))
    y = (
        np.sin(x[:, 0])
        + 0.5 * x[:, 1] ** 2
        + 0.3 * x[:, 2] * x[:, 3]
    ).reshape(-1, 1)

    indices = rng.permutation(len(x))
    train_idx, test_idx = indices[:400], indices[400:]
    return x[train_idx], y[train_idx], x[test_idx], y[test_idx]


def _run_four_input_experiment():
    x_train, y_train, x_test, y_test = _make_dataset()
    np.random.seed(7)
    net = FuzzyNeuralNetwork(input_dim=4, nodes_per_input=2, output_dim=1)

    def mse(x, y):
        return float(np.mean((net.forward(x) - y) ** 2))

    initial_train_mse = mse(x_train, y_train)
    initial_test_mse = mse(x_test, y_test)

    for _ in range(1000):
        prediction = net.forward(x_train)
        net.backward(x_train, prediction - y_train, lr=0.05)

    final_train_mse = mse(x_train, y_train)
    final_test_mse = mse(x_test, y_test)

    return (
        net,
        x_train,
        initial_train_mse,
        initial_test_mse,
        final_train_mse,
        final_test_mse,
    )


def test_four_input_network_has_sixteen_rules_and_learns():
    (
        net,
        _,
        initial_train_mse,
        initial_test_mse,
        final_train_mse,
        final_test_mse,
    ) = _run_four_input_experiment()

    assert net.rule.n_rules == 2 ** 4 == 16
    assert np.isfinite(final_train_mse)
    assert np.isfinite(final_test_mse)
    assert final_train_mse < initial_train_mse
    assert final_test_mse < initial_test_mse


def test_four_input_experiment_is_reproducible():
    first = _run_four_input_experiment()
    second = _run_four_input_experiment()

    np.testing.assert_allclose(first[2:], second[2:], rtol=0, atol=1e-12)


def test_matrix_forward_matches_layer_based_network_forward():
    np.random.seed(31)
    net = FuzzyNeuralNetwork(input_dim=4, nodes_per_input=2, output_dim=2)
    x = np.random.uniform(-1.0, 1.0, size=(9, 4))

    expected = net.forward(x)
    actual = matrix_forward(x, net.fuzz.c, net.fuzz.sigma, net.output.p)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)



def test_four_input_rule_layer_backward_matches_finite_difference():
    from neuro_fuzzy_service.core.rule_layer import RuleLayer

    rng = np.random.default_rng(44)
    layer = RuleLayer(input_dim=4, nodes_per_input=2)
    mu = rng.uniform(0.2, 0.9, size=(2, 8))
    grad_w = rng.normal(size=(2, 16))
    analytic = layer.backward(mu, grad_w)

    eps = 1e-6
    numeric = np.zeros_like(mu)
    for row in range(mu.shape[0]):
        for column in range(mu.shape[1]):
            plus = mu.copy()
            minus = mu.copy()
            plus[row, column] += eps
            minus[row, column] -= eps
            value_plus = np.sum(layer.forward(plus) * grad_w)
            value_minus = np.sum(layer.forward(minus) * grad_w)
            numeric[row, column] = (value_plus - value_minus) / (2 * eps)

    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)
