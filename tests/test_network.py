import numpy as np
from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork


def test_network_initialization():
    network = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=3, output_dim=1)
    assert network.input_dim == 2
    assert network.nodes_per_input == 3
    assert network.output_dim == 1
    assert network.output.p.shape == (9, 1)


def test_forward_output_shape_single_output():
    network = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=3, output_dim=1)
    x = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    y = network.forward(x)
    assert y.shape == (3, 1)


def test_forward_output_shape_multiple_outputs():
    network = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=3, output_dim=2)
    x = np.array([[0.1, 0.2], [0.3, 0.4]])
    y = network.forward(x)
    assert y.shape == (2, 2)


def test_forward_returns_finite_values():
    network = FuzzyNeuralNetwork(input_dim=3, nodes_per_input=2, output_dim=1)
    x = np.array([[0.0, 1.0, -1.0], [0.5, -0.5, 0.25]])
    y = network.forward(x)
    assert np.all(np.isfinite(y))


def test_forward_preserves_batch_size():
    network = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1)
    for batch_size in (1, 4, 10):
        x = np.zeros((batch_size, 2))
        y = network.forward(x)
        assert y.shape[0] == batch_size
