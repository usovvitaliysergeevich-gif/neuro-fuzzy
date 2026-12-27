import numpy as np
import pytest

from neuro_fuzzy_service.core.metrics import mae, mse, r2_score, rmse


def test_regression_metrics_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    assert mse(y_true, y_pred) == pytest.approx(4.0 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(4.0 / 3.0))
    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0)


def test_metrics_accept_column_vectors_and_identical_predictions():
    y = np.array([[1.0], [2.0], [3.0]])
    assert mse(y, y) == 0.0
    assert rmse(y, y) == 0.0
    assert mae(y, y) == 0.0
    assert r2_score(y, y) == 1.0


def test_r2_can_be_negative():
    y_true = np.array([0.0, 1.0, 2.0])
    y_pred = np.array([10.0, 10.0, 10.0])
    assert r2_score(y_true, y_pred) < 0.0


def test_r2_constant_target_finite_convention():
    y_true = np.array([2.0, 2.0, 2.0])
    assert r2_score(y_true, y_true) == 1.0
    assert r2_score(y_true, np.array([2.0, 2.0, 3.0])) == 0.0


def test_multi_output_metrics():
    y_true = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    y_pred = np.array([[1.0, 12.0], [2.0, 20.0], [5.0, 30.0]])
    assert mse(y_true, y_pred) == pytest.approx(8.0 / 6.0)
    assert mae(y_true, y_pred) == pytest.approx(4.0 / 6.0)
    assert r2_score(y_true, y_pred) == pytest.approx((-1.0 + 0.98) / 2)


@pytest.mark.parametrize(
    "true,pred",
    [
        ([], []),
        ([1.0, 2.0], [1.0]),
        ([[1.0, 2.0]], [1.0]),
        ([1.0, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.inf]),
    ],
)
def test_metrics_reject_invalid_inputs(true, pred):
    with pytest.raises(ValueError):
        mse(true, pred)
