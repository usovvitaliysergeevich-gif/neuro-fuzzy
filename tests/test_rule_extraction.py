import numpy as np

from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork


def test_extract_rules_returns_all_cartesian_combinations():
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=3, output_dim=1)

    rules = net.extract_rules()

    assert len(rules) == 9
    assert [rule["rule_index"] for rule in rules] == list(range(1, 10))
    assert all(len(rule["antecedents"]) == 2 for rule in rules)


def test_extract_rules_uses_actual_layer_parameters_and_rule_order():
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1)
    net.fuzz.c[:] = [[-0.8, 0.8], [-0.5, 0.5]]
    net.fuzz.sigma[:] = [[0.2, 0.3], [0.4, 0.6]]
    net.output.p[:, 0] = [10.0, 20.0, 30.0, 40.0]

    rules = net.extract_rules()

    assert [rule["consequent"] for rule in rules] == [10.0, 20.0, 30.0, 40.0]
    assert rules[0]["antecedents"] == [
        {"input_feature": 1, "mf_index": 1, "center": -0.8, "sigma": 0.2},
        {"input_feature": 2, "mf_index": 1, "center": -0.5, "sigma": 0.4},
    ]
    assert rules[1]["antecedents"][1]["mf_index"] == 2
    assert rules[2]["antecedents"][0]["mf_index"] == 2


def test_extract_rules_contains_readable_if_then_description():
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1)
    rule = net.extract_rules()[0]

    assert rule["rule_text"].startswith("IF x1 is Gaussian(")
    assert " AND x2 is Gaussian(" in rule["rule_text"]
    assert " THEN y = " in rule["rule_text"]


def test_extract_rules_supports_multiple_outputs():
    net = FuzzyNeuralNetwork(input_dim=1, nodes_per_input=2, output_dim=2)
    net.output.p[:] = [[1.25, -2.5], [3.0, 4.5]]

    rules = net.extract_rules()

    assert len(rules) == 2
    assert rules[0]["consequent"] == [1.25, -2.5]
    assert rules[1]["consequent"] == [3.0, 4.5]
    assert "y1 = 1.2500" in rules[0]["rule_text"]
    assert "y2 = -2.5000" in rules[0]["rule_text"]


def test_extract_rules_one_input_has_one_antecedent_per_rule():
    net = FuzzyNeuralNetwork(input_dim=1, nodes_per_input=3, output_dim=1)

    rules = net.extract_rules()

    assert len(rules) == 3
    assert all(len(rule["antecedents"]) == 1 for rule in rules)
    assert [rule["antecedents"][0]["mf_index"] for rule in rules] == [1, 2, 3]
