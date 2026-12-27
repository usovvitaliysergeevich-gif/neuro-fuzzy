import numpy as np
import pytest

from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from neuro_fuzzy_service.core.rule_layer import RuleLayer


def test_rule_layer_backward_matches_finite_difference():
    layer = RuleLayer(input_dim=2, nodes_per_input=3)
    mu = np.array([[0.2, 0.4, 0.8, 0.3, 0.5, 0.9]], dtype=float)
    grad_w = np.linspace(-0.7, 1.3, layer.n_rules).reshape(1, -1)
    analytic = layer.backward(mu, grad_w)

    eps = 1e-6
    numeric = np.zeros_like(mu)
    for j in range(mu.shape[1]):
        plus, minus = mu.copy(), mu.copy()
        plus[0, j] += eps
        minus[0, j] -= eps
        f_plus = np.sum(layer.forward(plus) * grad_w)
        f_minus = np.sum(layer.forward(minus) * grad_w)
        numeric[0, j] = (f_plus - f_minus) / (2 * eps)

    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_backward_updates_consequent_parameters():
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1)
    x = np.array([[0.1, 0.2], [0.4, 0.5], [0.7, 0.8]])
    before = net.output.p.copy()
    net.backward(x, np.ones((3, 1)), lr=0.01)
    assert not np.allclose(net.output.p, before)


def test_backward_updates_premise_parameters():
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1)
    net.fuzz.c[:] = np.array([[-0.5, 0.5], [-0.5, 0.5]])
    net.fuzz.sigma[:] = 1.0
    net.output.p[:] = np.array([[1.0], [-1.0], [0.5], [-0.5]])
    x = np.array([[-0.2, 0.1], [0.2, -0.1], [0.6, 0.4]])
    c_before = net.fuzz.c.copy()
    sigma_before = net.fuzz.sigma.copy()
    net.backward(x, np.ones((3, 1)), lr=0.01)
    assert not np.allclose(net.fuzz.c, c_before)
    assert not np.allclose(net.fuzz.sigma, sigma_before)
    assert np.all(net.fuzz.sigma > 0)


def test_backward_rejects_wrong_gradient_shape():
    net = FuzzyNeuralNetwork(input_dim=2, output_dim=1)
    x = np.zeros((3, 2))
    with pytest.raises(ValueError, match="grad_y must have shape"):
        net.backward(x, np.zeros((3, 2)), lr=0.01)


def test_backward_rejects_nonpositive_learning_rate():
    net = FuzzyNeuralNetwork(input_dim=2, output_dim=1)
    x = np.zeros((2, 2))
    with pytest.raises(ValueError, match="lr must be positive"):
        net.backward(x, np.zeros((2, 1)), lr=0)


def test_training_step_reduces_loss_on_simple_regression_data():
    np.random.seed(7)
    x = np.array([[-1.0, -0.5], [-0.5, 0.2], [0.0, 0.1], [0.5, 0.4], [1.0, 0.8]])
    target = 0.7 * x[:, 0:1] - 0.3 * x[:, 1:2] + 0.2
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1)

    def loss():
        error = net.forward(x) - target
        return float(np.mean(0.5 * error ** 2))

    initial_loss = loss()
    for _ in range(200):
        prediction = net.forward(x)
        net.backward(x, prediction - target, lr=0.03)
    final_loss = loss()

    assert np.isfinite(final_loss)
    assert final_loss < initial_loss


def test_full_anfis_can_fit_simple_nonlinear_curve():
    np.random.seed(3)
    x = np.linspace(-1.0, 1.0, 30).reshape(-1, 1)
    target = np.sin(3 * x)
    net = FuzzyNeuralNetwork(input_dim=1, nodes_per_input=3, output_dim=1)

    def loss():
        return float(np.mean(0.5 * (net.forward(x) - target) ** 2))

    initial_loss = loss()
    for _ in range(500):
        prediction = net.forward(x)
        net.backward(x, prediction - target, lr=0.03)
    assert net.rule.n_rules == 3
    assert loss() < initial_loss
