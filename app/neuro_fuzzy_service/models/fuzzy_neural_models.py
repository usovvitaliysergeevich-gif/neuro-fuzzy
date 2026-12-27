# app/neuro_fuzzy_service/models/fuzzy_neural_models.py
"""
Pydantic-модели для запросов/ответов микросервиса neuro_fuzzy_service.
Определяют формат конфигурации нечётко-нейронной сети с матричной реализацией.
Основаны на ANFIS-архитектуре Takagi-Sugeno 0-го порядка.
"""

from pydantic import BaseModel, Field
from uuid import UUID
from typing import Optional, List, Dict, Any

class FuzzyRule(BaseModel):
    """Одно нечёткое правило"""
    rule_text: str = Field(..., description="Читаемое текстовое представление правила")
    weight: float = Field(..., description="Вес правила (consequent)")
    centers: List[float] = Field(..., description="Центры Gaussian функций")
    sigmas: List[float] = Field(..., description="Сигмы (ширина) функций")

class FuzzyLayerConfig(BaseModel):
    """
    Конфигурация слоя фаззификации — ключевой для матричного вывода.
    Пользователь задаёт количество нечётких множеств на признак (узлы).
    """
    nodes_per_feature: int = Field(
        default=3,
        ge=2,
        le=10,
        description="Количество нечётких множеств (узлов) на один входной признак. "
                    "Рекомендуется 3–5 для баланса точности и сложности"
    )
    type: str = Field(
        default="gaussian",
        description="Тип функции принадлежности: 'gaussian' (по умолчанию, лучшая аппроксимация), "
                    "'triangular' (для интерпретируемости), 'bell'. Gaussian — стандарт ANFIS"
    )

class NetworkCreateRequest(BaseModel):
    """
    Модель запроса на создание задачи обучения.
    Формат JSON, который пользователь отправляет в POST /networks/.
    """
    name: str = Field(..., max_length=100, description="Название задачи (для метаданных в PostgreSQL)")
    dataset_id: UUID = Field(..., description="ID датасета из analysis_service (зелёный блок структуры 2)")
    fuzzification: FuzzyLayerConfig = Field(
        ..., 
        description="Конфигурация fuzzy-слоя — определяет структуру сети и матричный вывод"
    )
    epochs: int = Field(
        default=200, 
        ge=10, 
        le=5000, 
        description="Количество эпох обучения градиентным спуском"
    )
    learning_rate: float = Field(
        default=0.01, 
        gt=0, 
        le=0.5, 
        description="Скорость обучения (адаптивно для параметров c, sigma, p)"
    )
    batch_size: Optional[int] = Field(
        default=32, 
        ge=8, 
        le=1024, 
        description="Размер батча (для будущего расширения на мини-батчи)"
    )

class TrainingProgressResponse(BaseModel):
    """
    Модель для публикации прогресса в NATS (тема training.progress.{task_id}).
    Фронт подпишется и отобразит realtime-метрики.
    """
    task_id: UUID
    epoch: int
    total_epochs: int
    loss: float
    status: str = Field(description="training | completed | failed")
    metrics: Optional[dict] = Field(default={}, description="Дополнительные метрики, e.g., {'r2': 0.92}")

class NetworkStatusResponse(BaseModel):
    """
    Ответ на GET /networks/{task_id} — статус + метрики из PostgreSQL/Redis.
    """
    task_id: UUID
    name: str
    status: str
    minio_path: Optional[str] = Field(None, description="Путь к .npz модели в MinIO после completed")
    current_epoch: Optional[int] = None
    loss: Optional[float] = None

class FuzzyExportResponse(BaseModel):
    """Ответ на запрос экспорта правил"""
    model_id: str
    rules: List[FuzzyRule] = Field(..., description="Список извлечённых правил")
    centers: List[List[float]] = Field(..., description="Матрица центров c")
    sigmas: List[List[float]] = Field(..., description="Матрица сигм")
    num_rules: int = Field(..., description="Общее количество правил")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Дополнительная информация")