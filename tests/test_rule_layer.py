import numpy as np
import pytest
from app.neuro_fuzzy_service.core.rule_layer import RuleLayer

def test_rule_layer_output_shape():
    layer = RuleLayer(input_dim=2, nodes_per_input=2)
    result = layer.forward(np.array([[0.2, 0.5, 0.4, 0.8]]))
    assert result.shape == (1, 4)

def test_rule_activations_are_cartesian_products():
    layer = RuleLayer(input_dim=2, nodes_per_input=2)
    result = layer.forward(np.array([[0.2, 0.5, 0.4, 0.8]]))
    np.testing.assert_allclose(result, [[0.08, 0.16, 0.20, 0.40]])

def test_rule_count_is_nodes_per_input_power_input_dim():
    assert RuleLayer(4, 3).n_rules == 81

def test_rule_activation_is_clipped_when_product_is_zero():
    layer = RuleLayer(input_dim=2, nodes_per_input=2)
    assert np.all(layer.forward(np.zeros((1, 4))) > 0)

def test_rejects_wrong_input_shape():
    with pytest.raises(ValueError):
        RuleLayer(2, 2).forward(np.zeros((1, 3)))
