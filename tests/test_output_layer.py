import numpy as np
from app.neuro_fuzzy_service.core.output_layer import OutputLayer


def test_output_shape_single_output():
    layer = OutputLayer(n_rules=3, output_dim=1)
    w_bar = np.array([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]])
    x = np.zeros((2, 1))
    result = layer.forward(w_bar, x)
    assert result.shape == (2, 1)


def test_output_is_weighted_sum_for_single_output():
    layer = OutputLayer(n_rules=3, output_dim=1)
    layer.p = np.array([[10.0], [20.0], [30.0]])
    w_bar = np.array([[0.2, 0.3, 0.5]])
    result = layer.forward(w_bar, np.zeros((1, 1)))
    np.testing.assert_allclose(result, [[23.0]])


def test_output_shape_multiple_outputs():
    layer = OutputLayer(n_rules=2, output_dim=2)
    layer.p = np.array([[1.0, 10.0], [3.0, 30.0]])
    w_bar = np.array([[0.25, 0.75], [0.5, 0.5]])
    result = layer.forward(w_bar, np.zeros((2, 1)))
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[2.5, 25.0], [2.0, 20.0]])


def test_backward_gradient_shape():
    layer = OutputLayer(n_rules=3, output_dim=2)
    w_bar = np.array([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]])
    grad_y = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = layer.backward(w_bar, grad_y)
    assert result.shape == (3, 2)


def test_backward_gradient_values():
    layer = OutputLayer(n_rules=2, output_dim=2)
    w_bar = np.array([[0.25, 0.75], [0.5, 0.5]])
    grad_y = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = layer.backward(w_bar, grad_y)
    expected = np.array([[0.25*1.0 + 0.5*3.0, 0.25*2.0 + 0.5*4.0],
                          [0.75*1.0 + 0.5*3.0, 0.75*2.0 + 0.5*4.0]])
    np.testing.assert_allclose(result, expected)
