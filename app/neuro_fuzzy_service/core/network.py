from typing import List
import numpy as np

from ..matrix_impl.fuzzification import FuzzificationLayer
from ..matrix_impl.matrix_forward import matrix_forward
from .normalization import NormalizationLayer
from .output_layer import OutputLayer
from .rule_layer import RuleLayer


def _format_linear_consequent(coeffs: np.ndarray, bias: float) -> str:
    terms = []
    for idx, coef in enumerate(coeffs, start=1):
        val = float(coef)
        if not terms:
            terms.append(f"{val:.4f}*x{idx}")
        else:
            sign = "+" if val >= 0 else "-"
            terms.append(f"{sign} {abs(val):.4f}*x{idx}")
    b_val = float(bias)
    if not terms:
        return f"{b_val:.4f}"
    sign = "+" if b_val >= 0 else "-"
    terms.append(f"{sign} {abs(b_val):.4f}")
    return " ".join(terms)


class FuzzyNeuralNetwork:
    """ANFIS-style fuzzy neural network supporting 0th- and 1st-order Takagi-Sugeno rules."""

    def __init__(
        self,
        input_dim: int,
        nodes_per_input: int = 3,
        output_dim: int = 1,
        sugeno_order: int = 0,
    ):
        if sugeno_order not in (0, 1):
            raise ValueError("sugeno_order must be 0 or 1")
        self.input_dim = input_dim
        self.nodes_per_input = nodes_per_input
        self.output_dim = output_dim
        self.sugeno_order = sugeno_order
        self.fuzz = FuzzificationLayer(input_dim, nodes_per_input)
        self.rule = RuleLayer(input_dim=input_dim, nodes_per_input=nodes_per_input)
        self.norm = NormalizationLayer()
        self.output = OutputLayer(
            n_rules=self.rule.n_rules,
            output_dim=output_dim,
            input_dim=input_dim,
            sugeno_order=sugeno_order,
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        mu = self.fuzz.forward(x)
        w = self.rule.forward(mu)
        w_bar = self.norm.forward(w)
        return self.output.forward(w_bar, x)

    def fit_consequents(self, x: np.ndarray, y: np.ndarray, l2_reg: float = 1e-2) -> bool:
        """Update consequent parameters with regularized least squares (hybrid step)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1 and self.output_dim == 1:
            y = y.reshape(-1, 1)
        mu = self.fuzz.forward(x)
        w = self.rule.forward(mu)
        w_bar = self.norm.forward(w)
        return self.output.fit_least_squares(w_bar, x, y, l2_reg=l2_reg)

    def backward(
        self,
        x: np.ndarray,
        grad_y: np.ndarray,
        lr: float,
        update_consequents: bool = True,
    ):
        """Apply one mean-gradient descent step."""
        x = np.asarray(x, dtype=float)
        grad_y = np.asarray(grad_y, dtype=float)
        if grad_y.ndim == 1 and self.output_dim == 1:
            grad_y = grad_y.reshape(-1, 1)
        if grad_y.shape != (x.shape[0], self.output_dim):
            raise ValueError(
                f"grad_y must have shape {(x.shape[0], self.output_dim)}, "
                f"got {grad_y.shape}"
            )
        if lr <= 0:
            raise ValueError("lr must be positive")

        mu = self.fuzz.forward(x)
        w = self.rule.forward(mu)
        w_bar = self.norm.forward(w)

        if update_consequents:
            grad_p = self.output.backward(w_bar, grad_y, x) / x.shape[0]
        else:
            grad_p = None

        grad_w_bar = self.output.grad_w_bar(grad_y, x)
        grad_w = self.norm.backward(grad_w_bar)
        grad_mu = self.rule.backward(mu, grad_w)

        if grad_p is not None:
            self.output.p -= lr * grad_p
        self.fuzz.backward(x, grad_mu, lr)

        min_sigma = getattr(self.fuzz, "min_sigma", FuzzificationLayer.MIN_SIGMA)
        self.fuzz.sigma = np.maximum(self.fuzz.sigma, min_sigma)

    def save(self, path: str):
        """Save network weights and architecture metadata to a .npz file."""
        np.savez(
            path,
            c=self.fuzz.c,
            sigma=self.fuzz.sigma,
            p=self.output.p,
            input_dim=self.input_dim,
            nodes_per_input=self.nodes_per_input,
            output_dim=self.output_dim,
            sugeno_order=self.sugeno_order,
        )

    @classmethod
    def load(cls, path: str) -> "FuzzyNeuralNetwork":
        """Load a saved network from a .npz archive."""
        data = np.load(path)
        p = data["p"]
        if "sugeno_order" in data:
            sugeno_order = int(data["sugeno_order"])
        else:
            sugeno_order = 1 if p.ndim == 3 else 0
        output_dim = int(data["output_dim"]) if "output_dim" in data else p.shape[-1]

        net = cls(
            input_dim=int(data["input_dim"]),
            nodes_per_input=int(data["nodes_per_input"]),
            output_dim=output_dim,
            sugeno_order=sugeno_order,
        )
        net.fuzz.c = data["c"]
        net.fuzz.sigma = data["sigma"]
        net.output.p = p
        return net

    def extract_rules(self) -> List[dict]:
        """Extract the full fuzzy rule base in structured and text form."""
        rules = []
        rule_indices = self.rule.rule_indices

        for rule_number, combination in enumerate(rule_indices, start=1):
            antecedents = []
            conditions = []

            for feature_index, mf_index in enumerate(combination):
                center = float(self.fuzz.c[feature_index, mf_index])
                sigma = float(self.fuzz.sigma[feature_index, mf_index])
                antecedents.append({
                    "input_feature": feature_index + 1,
                    "mf_index": int(mf_index) + 1,
                    "center": center,
                    "sigma": sigma,
                })
                conditions.append(
                    f"x{feature_index + 1} is Gaussian("
                    f"center={center:.3f}, sigma={sigma:.3f})"
                )

            if self.sugeno_order == 0:
                consequent_values = self.output.p[rule_number - 1].astype(float)
                if self.output_dim == 1:
                    consequent = float(consequent_values[0])
                    consequent_text = f"y = {consequent:.4f}"
                else:
                    consequent = consequent_values.tolist()
                    consequent_text = ", ".join(
                        f"y{output_index + 1} = {value:.4f}"
                        for output_index, value in enumerate(consequent_values)
                    )
            else:
                params = self.output.p[rule_number - 1].astype(float)
                if self.output_dim == 1:
                    coeffs = params[:-1, 0]
                    bias = float(params[-1, 0])
                    consequent = {
                        "coefficients": [float(v) for v in coeffs],
                        "bias": bias,
                    }
                    consequent_text = f"y = {_format_linear_consequent(coeffs, bias)}"
                else:
                    consequent = []
                    parts = []
                    for output_index in range(self.output_dim):
                        coeffs = params[:-1, output_index]
                        bias = float(params[-1, output_index])
                        consequent.append({
                            "coefficients": [float(v) for v in coeffs],
                            "bias": bias,
                        })
                        parts.append(
                            f"y{output_index + 1} = {_format_linear_consequent(coeffs, bias)}"
                        )
                    consequent_text = ", ".join(parts)

            rule_text = f"IF {' AND '.join(conditions)} THEN {consequent_text}"
            rules.append({
                "rule_index": rule_number,
                "antecedents": antecedents,
                "consequent": consequent,
                "rule_text": rule_text,
            })

        return rules
