import numpy as np
import pytest

from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork


@pytest.mark.parametrize(
    ("input_dim", "nodes_per_input", "expected_rules"),
    [
        (1, 3, 3),
        (2, 3, 9),
        (4, 2, 16),
    ],
)
def test_network_uses_full_combinatorial_rule_base(
    input_dim, nodes_per_input, expected_rules
):
    net = FuzzyNeuralNetwork(
        input_dim=input_dim,
        nodes_per_input=nodes_per_input,
        output_dim=1,
    )
    assert net.rule.n_rules == expected_rules
    assert net.output.p.shape == (expected_rules, 1)


def test_single_input_network_can_produce_input_dependent_predictions():
    np.random.seed(11)
    net = FuzzyNeuralNetwork(input_dim=1, nodes_per_input=3, output_dim=1)
    net.fuzz.c[:] = np.array([[-0.8, 0.0, 0.8]])
    net.fuzz.sigma[:] = 0.4
    net.output.p[:] = np.array([[-1.0], [0.0], [1.0]])

    x = np.linspace(-1.0, 1.0, 11).reshape(-1, 1)
    predictions = net.forward(x)

    assert predictions.shape == (11, 1)
    assert np.ptp(predictions) > 0.5
