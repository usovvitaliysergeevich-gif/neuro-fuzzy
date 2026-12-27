"""Request and response schemas for the HTTP API."""
from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


# Maximum number of fuzzy rules allowed in a single training request.
MAX_RULES = 1024


class TrainingRequest(BaseModel):
    dataset_id: UUID
    feature_columns: list[str] = Field(min_length=1)
    target_columns: list[str] = Field(min_length=1)
    epochs: int = Field(default=200, ge=1, le=5000)
    learning_rate: float = Field(default=0.03, gt=0, le=0.5)
    nodes_per_input: int = Field(default=2, ge=1, le=5)
    sugeno_order: Literal[0, 1] = Field(default=0)
    train_fraction: float = Field(default=0.70, gt=0, lt=1)
    validation_fraction: float = Field(default=0.15, gt=0, lt=1)
    test_fraction: float = Field(default=0.15, gt=0, lt=1)
    random_state: int = 17

    @model_validator(mode="after")
    def _check_rule_count(self) -> "TrainingRequest":
        # Hard cap on the rule base size (nodes_per_input ** input_dim).
        # With more than MAX_RULES rules the Worker would allocate an
        # exponential rule matrix and could exhaust memory (OOM), so
        # oversized requests are rejected early with HTTP 422.
        rules = self.nodes_per_input ** len(self.feature_columns)
        if rules > MAX_RULES:
            raise ValueError(
                f"Rule base too large: {self.nodes_per_input}^{len(self.feature_columns)} "
                f"= {rules} exceeds the limit of {MAX_RULES}. "
                "Reduce nodes_per_input or feature_columns."
            )
        return self


class AnfisPredictRequest(BaseModel):
    """Raw (unscaled) feature rows for applying a trained ANFIS model."""

    rows: list[list[float]] = Field(min_length=1, max_length=1000)


class DatasetUploadResponse(BaseModel):
    dataset_id: UUID
    filename: str
    size_bytes: int
    columns: list[str]
    rows: int


class TrainingAcceptedResponse(BaseModel):
    task_id: UUID
    dataset_id: UUID
    status: str


class TaskStatusResponse(BaseModel):
    task_id: UUID
    dataset_id: UUID
    status: str
    current_epoch: int = 0
    total_epochs: int
    error: str | None = None


class TrainingHistory(BaseModel):
    epochs: list[int] = Field(default_factory=list)
    train_loss: list[float] = Field(default_factory=list)
    val_loss: list[float] = Field(default_factory=list)


class TestPredictions(BaseModel):
    y_true: list[list[float]] = Field(default_factory=list)
    y_pred: list[list[float]] = Field(default_factory=list)


class TrainingResultsResponse(BaseModel):
    task_id: UUID
    status: str
    sugeno_order: int = 0
    best_epoch: int
    rules_count: int
    split: dict[str, int]
    metrics: dict[str, float]
    feature_columns: list[str]
    target_columns: list[str]
    history: TrainingHistory = Field(default_factory=TrainingHistory)
    test_predictions: TestPredictions = Field(default_factory=TestPredictions)


class DatasetRenameRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)


class DatasetURLRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
