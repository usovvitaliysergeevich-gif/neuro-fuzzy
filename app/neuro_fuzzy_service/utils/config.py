"""Configuration for the legacy matrix-based ANFIS modules.

The deployed API and worker use the environment-backed infrastructure
adapter. This module remains for the older matrix implementation and must not
require a repository-local settings.json just to import application modules.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


class DatabaseSettings(BaseModel):
    host: str = "localhost"
    port: int = 5432
    user: str = "dataanalysis"
    password: str = ""
    name: str = "neuro_fuzzy"
    url: str

    @field_validator("url")
    @classmethod
    def check_db_url(cls, value: str) -> str:
        if not value.startswith("postgresql+asyncpg://"):
            raise ValueError("DB URL должен использовать asyncpg драйвер для асинхронности")
        return value


class MinIOSettings(BaseModel):
    endpoint: str = "localhost:9000"
    access_key: str = "dataanalysis"
    secret_key: str = ""
    secure: bool = False
    bucket_models: str = "trained-models"
    bucket_datasets: str = "datasets"
    client_url: str = "http://localhost:9000"
    web_url: str = "http://localhost:9001"


class NATSSettings(BaseModel):
    servers: List[str] = Field(default_factory=lambda: ["nats://localhost:4222"])
    progress_subject_template: str = "training.progress.{}"


class ServicesSettings(BaseModel):
    analysis_service_url: str = "http://localhost:8001"
    dataset_download_endpoint: str = "/api/v1/datasets/{dataset_id}/download"

    @field_validator("analysis_service_url")
    @classmethod
    def check_service_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("URL сервиса должен начинаться с http/https")
        return value


class TrainingSettings(BaseModel):
    default_epochs: int = 200
    default_nodes_per_input: int = 3
    progress_publish_interval: int = 5


class Settings(BaseModel):
    project_name: str = "Neuro-Fuzzy No-Code Service"
    database: DatabaseSettings
    minio: MinIOSettings = Field(default_factory=MinIOSettings)
    nats: NATSSettings = Field(default_factory=NATSSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    services: ServicesSettings = Field(default_factory=ServicesSettings)

    @classmethod
    def load(cls) -> "Settings":
        # Optional local JSON is retained for compatibility; it is not required
        # in the Docker image and must not contain production credentials.
        path = Path(__file__).resolve().parents[3] / "settings.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

        db_url = os.getenv("DB_URL", "postgresql+asyncpg://dataanalysis:@localhost:5432/neuro_fuzzy")
        if db_url.startswith("postgresql://"):
            db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)
        parsed = urlparse(db_url)
        database = data.get("database", {})
        database.update({
            "url": db_url,
            "host": parsed.hostname or "localhost",
            "port": parsed.port or 5432,
            "user": parsed.username or "dataanalysis",
            "password": parsed.password or "",
            "name": (parsed.path or "/neuro_fuzzy").lstrip("/") or "neuro_fuzzy",
        })
        data["database"] = database

        minio = data.get("minio", {})
        minio.update({
            "endpoint": os.getenv("MINIO_ENDPOINT", minio.get("endpoint", "localhost:9000")),
            "access_key": os.getenv("MINIO_ACCESS_KEY", minio.get("access_key", "dataanalysis")),
            "secret_key": os.getenv("MINIO_SECRET_KEY", minio.get("secret_key", "")),
            "bucket_models": os.getenv("MINIO_BUCKET_MODELS", minio.get("bucket_models", "trained-models")),
            "bucket_datasets": os.getenv("MINIO_BUCKET_DATASETS", minio.get("bucket_datasets", "datasets")),
        })
        data["minio"] = minio

        nats = data.get("nats", {})
        nats["servers"] = [os.getenv("NATS_URL", nats.get("servers", ["nats://localhost:4222"])[0])]
        data["nats"] = nats
        data.setdefault("training", {})
        data.setdefault("services", {})
        data["services"]["analysis_service_url"] = os.getenv(
            "ANALYSIS_SERVICE_URL", data["services"].get("analysis_service_url", "http://localhost:8001")
        )
        data["services"].setdefault("dataset_download_endpoint", "/api/v1/datasets/{dataset_id}/download")
        return cls(**data)


settings = Settings.load()
