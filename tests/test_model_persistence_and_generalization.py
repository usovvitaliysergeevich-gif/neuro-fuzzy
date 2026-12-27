import numpy as np

from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork


def test_save_load_preserves_predictions_and_dimensions(tmp_path):
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=3)
    x = np.array([[0.1, 0.2], [0.5, 0.8], [0.9, 0.3]])
    expected = net.forward(x)
    path = tmp_path / "model.npz"

    net.save(str(path))
    loaded = FuzzyNeuralNetwork.load(str(path))

    assert loaded.input_dim == 2
    assert loaded.nodes_per_input == 2
    assert loaded.output_dim == 3
    np.testing.assert_allclose(loaded.forward(x), expected, rtol=1e-12, atol=1e-12)


def test_train_test_split_evaluation_is_separate_and_finite():
    np.random.seed(12)
    x = np.linspace(-1, 1, 40).reshape(-1, 1)
    y = 0.8 * x + 0.15
    x_train, x_test = x[:30], x[30:]
    y_train, y_test = y[:30], y[30:]

    net = FuzzyNeuralNetwork(input_dim=1, nodes_per_input=2, output_dim=1)
    train_losses = []
    for _ in range(150):
        pred = net.forward(x_train)
        train_losses.append(float(np.mean(0.5 * (pred - y_train) ** 2)))
        net.backward(x_train, pred - y_train, lr=0.02)

    train_pred = net.forward(x_train)
    test_pred = net.forward(x_test)
    train_loss = float(np.mean(0.5 * (train_pred - y_train) ** 2))
    test_loss = float(np.mean(0.5 * (test_pred - y_test) ** 2))

    assert np.isfinite(train_loss)
    assert np.isfinite(test_loss)
    assert train_loss < train_losses[0]
    # The held-out test set is evaluated but never used for parameter updates.
    assert test_pred.shape == y_test.shape
