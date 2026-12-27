import numpy as np

from experiments.overfitting import run_configuration


def test_overfitting_experiment_separates_training_and_validation():
    result = run_configuration(nodes_per_input=2, epochs=1200)

    history = result["history"]
    train = np.array([row["train_mse"] for row in history])
    validation = np.array([row["validation_mse"] for row in history])

    assert result["rules"] == 16
    assert np.all(np.isfinite(train))
    assert np.all(np.isfinite(validation))
    # The training data are fitted progressively.
    assert train[-1] < train[0]
    # Validation reaches a minimum and then deteriorates: overfitting signal.
    assert result["best_epoch"] < 1200
    assert validation[-1] > result["best_validation_mse"] * 1.5
    # The restored model is the best-validation checkpoint.
    assert result["best_model"].output.p.shape == (16, 1)


def test_higher_rule_count_is_recorded_for_three_membership_functions():
    result = run_configuration(nodes_per_input=3, epochs=100)
    assert result["rules"] == 81
    assert result["best_model"].rule.n_rules == 81
