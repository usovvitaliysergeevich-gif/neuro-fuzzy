import numpy as np
from ..core.layer import Layer


class FuzzificationLayer(Layer):
    MIN_SIGMA = 0.2
    GRAD_CLIP = 1.0

    def __init__(
        self,
        input_dim: int,
        nodes_per_input: int = 3,
        min_sigma: float = MIN_SIGMA,
        grad_clip: float | None = GRAD_CLIP,
    ):
        self.input_dim = input_dim
        self.nodes_per_input = nodes_per_input
        self.n_nodes = input_dim * nodes_per_input
        self.min_sigma = float(min_sigma)
        self.grad_clip = None if grad_clip is None else float(grad_clip)

        # Параметры гауссиан: центры c и ширины sigma
        self.c = np.random.uniform(-1, 1, size=(input_dim, nodes_per_input))
        self.sigma = np.random.uniform(0.5, 2.0, size=(input_dim, nodes_per_input))

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (batch_size, input_dim)
        # Возвращает: (batch_size, n_nodes)
        batch_size = x.shape[0]
        mu = np.zeros((batch_size, self.n_nodes))
        safe_sigma = np.maximum(self.sigma, 1e-6)

        for i in range(self.input_dim):
            for j in range(self.nodes_per_input):
                node_idx = i * self.nodes_per_input + j
                diff = x[:, i:i+1] - self.c[i, j]
                mu[:, node_idx] = np.exp(-0.5 * (diff / safe_sigma[i, j]) ** 2).flatten()
        return mu

    def backward(self, x: np.ndarray, grad_output: np.ndarray, lr: float) -> None:
        """
        Обратное распространение для обновления premise parameters (c, sigma).
        grad_output: (batch_size, n_nodes) — градиент по mu от следующего слоя.
        lr: learning_rate из TrainingRequest.
        Обновляет self.c и self.sigma in-place с ограничением градиентов
        и защитой от схлопывания ширин sigma (min_sigma).
        """
        batch_size = x.shape[0]
        grad_c = np.zeros_like(self.c)  # (input_dim, nodes_per_input)
        grad_sigma = np.zeros_like(self.sigma)
        safe_sigma = np.maximum(self.sigma, self.min_sigma)

        # Матричное вычисление градиентов (без циклов по batch — O(1) по batch)
        for i in range(self.input_dim):
            for j in range(self.nodes_per_input):
                node_idx = i * self.nodes_per_input + j
                diff = x[:, i:i+1] - self.c[i, j]  # (batch, 1)
                mu_ij = np.exp(-0.5 * (diff / safe_sigma[i, j]) ** 2)  # (batch, 1)

                # dmu/dc = mu * (diff / sigma^2)
                dmu_dc = mu_ij * (diff / (safe_sigma[i, j] ** 2))

                # dmu/dsigma = mu * (diff^2 / sigma^3)
                dmu_dsigma = mu_ij * ((diff ** 2) / (safe_sigma[i, j] ** 3))

                # Суммируем по batch
                grad_c[i, j] = np.sum(grad_output[:, node_idx:node_idx+1] * dmu_dc)
                grad_sigma[i, j] = np.sum(grad_output[:, node_idx:node_idx+1] * dmu_dsigma)

        # Нормализация по batch
        grad_c /= batch_size
        grad_sigma /= batch_size

        # Защита от взрыва градиентов при большом масштабе целевой переменной y
        if self.grad_clip is not None:
            grad_c = np.clip(grad_c, -self.grad_clip, self.grad_clip)
            grad_sigma = np.clip(grad_sigma, -self.grad_clip, self.grad_clip)

        # Обновление параметров с нижней границей sigma >= min_sigma
        self.c -= lr * grad_c
        self.sigma = np.maximum(self.sigma - lr * grad_sigma, self.min_sigma)
