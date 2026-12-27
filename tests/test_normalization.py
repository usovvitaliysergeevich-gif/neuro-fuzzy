import numpy as np

from app.neuro_fuzzy_service.core.normalization import NormalizationLayer


def test_normalization_output_shape():
    layer = NormalizationLayer()
    w = np.array([[2.0, 3.0, 5.0], [1.0, 1.0, 2.0]])
    assert layer.forward(w).shape == w.shape


def test_normalized_weights_sum_to_one_for_each_sample():
    layer = NormalizationLayer()
    w = np.array([[2.0, 3.0, 5.0], [1.0, 1.0, 2.0]])
    result = layer.forward(w)
    assert np.allclose(result.sum(axis=1), 1.0)


def test_normalization_values_are_correct():
    layer = NormalizationLayer()
    w = np.array([[2.0, 3.0, 5.0]])
    result = layer.forward(w)
    assert np.allclose(result, [[0.2, 0.3, 0.5]])


def test_normalization_is_invariant_to_positive_scaling():
    layer = NormalizationLayer()
    w = np.array([[2.0, 3.0, 5.0]])
    scaled = w * 7.0
    assert np.allclose(layer.forward(w), layer.forward(scaled))


def test_zero_weights_do_not_produce_nan_or_inf():
    layer = NormalizationLayer()
    w = np.array([[0.0, 0.0, 0.0]])
    result = layer.forward(w)
    assert np.all(np.isfinite(result))
    assert np.allclose(result, [[0.0, 0.0, 0.0]])


def test_backward_matches_finite_difference():
    w = np.array([[0.2, 0.3, 0.5]])
    upstream = np.array([[0.7, -0.2, 0.4]])
    layer = NormalizationLayer()
    layer.forward(w)
    analytic = layer.backward(upstream)

    eps = 1e-6
    numerical = np.zeros_like(w)
    for j in range(w.shape[1]):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[0, j] += eps
        w_minus[0, j] -= eps
        f_plus = np.sum(NormalizationLayer().forward(w_plus) * upstream)
        f_minus = np.sum(NormalizationLayer().forward(w_minus) * upstream)
        numerical[0, j] = (f_plus - f_minus) / (2 * eps)

    assert np.allclose(analytic, numerical, atol=1e-5)
