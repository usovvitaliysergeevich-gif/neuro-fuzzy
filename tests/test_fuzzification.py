import numpy as np
from app.neuro_fuzzy_service.matrix_impl.fuzzification import FuzzificationLayer

def make_layer():
    layer = FuzzificationLayer(input_dim=1, nodes_per_input=2)
    layer.c = np.array([[0.0, 1.0]])
    layer.sigma = np.array([[1.0, 1.0]])
    return layer

def test_fuzzification_output_shape():
    assert make_layer().forward(np.array([[0.0], [0.5], [1.0]])).shape == (3, 2)

def test_membership_is_one_at_gaussian_center():
    result = make_layer().forward(np.array([[0.0], [1.0]]))
    assert np.allclose(result, [[1.0, np.exp(-0.5)], [np.exp(-0.5), 1.0]])

def test_membership_values_are_between_zero_and_one():
    result = make_layer().forward(np.array([[-2.0], [0.0], [0.5], [3.0]]))
    assert np.all(result >= 0.0) and np.all(result <= 1.0)

def test_membership_decreases_as_input_moves_away_from_center():
    result = make_layer().forward(np.array([[0.0], [1.0], [2.0]]))
    assert result[0, 0] > result[1, 0] > result[2, 0]

def test_nodes_are_flattened_feature_by_feature():
    layer = FuzzificationLayer(input_dim=2, nodes_per_input=2)
    layer.c = np.array([[0.0, 1.0], [10.0, 20.0]])
    layer.sigma = np.ones((2, 2))
    result = layer.forward(np.array([[0.0, 10.0]]))
    assert result.shape == (1, 4)
    assert np.allclose(result, [[1.0, np.exp(-0.5), 1.0, np.exp(-50.0)]])
