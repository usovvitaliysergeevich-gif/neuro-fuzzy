import numpy as np
from .layer import Layer


class OutputLayer(Layer):
    """Takagi-Sugeno consequent layer supporting 0th-order and 1st-order rules."""

    MAX_LSE_PARAMS = 512

    def __init__(
        self,
        n_rules: int,
        output_dim: int = 1,
        input_dim: int | None = None,
        sugeno_order: int = 0,
    ):
        if sugeno_order not in (0, 1):
            raise ValueError("sugeno_order must be 0 or 1")
        if sugeno_order == 1 and (input_dim is None or input_dim < 1):
            raise ValueError("input_dim must be positive when sugeno_order=1")

        self.output_dim = output_dim
        self.n_rules = n_rules
        self.input_dim = input_dim
        self.sugeno_order = sugeno_order

        if sugeno_order == 0:
            self.p = np.random.uniform(-1, 1, (n_rules, output_dim))
        else:
            # Last entry along axis 1 is the bias term: f_r(x) = sum_k a_{r,k}*x_k + b_r
            self.p = np.random.uniform(-1, 1, (n_rules, input_dim + 1, output_dim))

    @staticmethod
    def _augment_x(x: np.ndarray) -> np.ndarray:
        return np.hstack([x, np.ones((x.shape[0], 1), dtype=float)])

    def rule_outputs(self, x: np.ndarray) -> np.ndarray:
        if self.sugeno_order == 0:
            return np.broadcast_to(
                self.p[np.newaxis, :, :],
                (x.shape[0], self.n_rules, self.output_dim),
            )
        x_aug = self._augment_x(x)
        return np.einsum("bd,rdq->brq", x_aug, self.p)

    def forward(self, w_bar: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.sugeno_order == 0:
            return np.sum(w_bar[:, :, np.newaxis] * self.p[np.newaxis, :, :], axis=1)
        rule_out = self.rule_outputs(x)
        return np.einsum("br,brq->bq", w_bar, rule_out)

    def backward(
        self,
        w_bar: np.ndarray,
        grad_y: np.ndarray,
        x: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.sugeno_order == 0:
            return np.sum(w_bar[:, :, np.newaxis] * grad_y[:, np.newaxis, :], axis=0)
        if x is None:
            raise ValueError("x is required for OutputLayer.backward when sugeno_order=1")
        x_aug = self._augment_x(x)
        return np.einsum("br,bd,bq->rdq", w_bar, x_aug, grad_y)

    def grad_w_bar(self, grad_y: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.sugeno_order == 0:
            return np.einsum("bq,rq->br", grad_y, self.p)
        rule_out = self.rule_outputs(x)
        return np.einsum("bq,brq->br", grad_y, rule_out)

    def fit_least_squares(
        self,
        w_bar: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        l2_reg: float = 1e-2,
    ) -> bool:
        """Fit consequent parameters via ridge-regularized least squares."""
        batch_size = w_bar.shape[0]
        if self.sugeno_order == 0:
            design = w_bar
        else:
            x_aug = self._augment_x(x)
            design = (w_bar[:, :, np.newaxis] * x_aug[:, np.newaxis, :]).reshape(batch_size, -1)

        n_params = design.shape[1]
        if n_params > self.MAX_LSE_PARAMS:
            return False

        lhs = design.T @ design + float(l2_reg) * np.eye(n_params, dtype=float)
        rhs = design.T @ y
        try:
            theta = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            theta, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)

        if not np.all(np.isfinite(theta)):
            return False
        self.p = theta.reshape(self.p.shape)
        return True
