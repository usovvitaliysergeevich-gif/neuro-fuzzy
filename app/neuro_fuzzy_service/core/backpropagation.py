import numpy as np
from typing import Tuple
from app.neuro_fuzzy_service.core.network import FuzzyNeuralNetwork  # Абсолютный импорт для избежания циклов

def train_epoch(network: FuzzyNeuralNetwork, x_batch: np.ndarray, y_batch: np.ndarray, lr=0.01):
    network.y_true = y_batch  # Кэш для loss
    y_pred = network.forward(x_batch)
    loss = np.mean((y_pred - y_batch) ** 2)
    grad_y = 2 * (y_pred - y_batch) / len(y_batch)  # MSE grad
    network.backward(x_batch, grad_y, lr)  # Теперь полный!
    return loss
