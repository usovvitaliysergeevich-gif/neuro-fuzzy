import numpy as np
from .layer import Layer

class NormalizationLayer(Layer):
    r"""
    Слой нормализации весов правил: \bar{w}_i = w_i / \sum_j w_j
    """
    def __init__(self):
        self.w = None          # Кэш входа (активации правил)
        self.sum_w = None      # Кэш суммы весов
        self.w_bar = None      # Кэш нормализованных весов

    def forward(self, w: np.ndarray) -> np.ndarray:
        """
        w: (batch_size, n_rules)
        return: \bar{w} (batch_size, n_rules)
        """
        self.w = w
        self.sum_w = np.sum(w, axis=1, keepdims=True)
        self.sum_w[self.sum_w == 0] = 1e-10
        self.w_bar = w / self.sum_w
        return self.w_bar

    def backward(self, grad_w_bar: np.ndarray) -> np.ndarray:
        """
        grad_w_bar: градиент по выходу слоя (batch_size, n_rules)
        return: градиент по входу слоя w (batch_size, n_rules)
        """
        batch_size = grad_w_bar.shape[0]
        
        weighted_grad_sum = np.sum(grad_w_bar * self.w_bar, axis=1, keepdims=True)
        grad_w = (grad_w_bar - weighted_grad_sum) / self.sum_w

        return grad_w