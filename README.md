# Neuro-Fuzzy Service

Сервис для работы с табличными данными (CSV/XLSX), базового анализа и обучения нейро-нечёткой сети ANFIS (Такаги–Сугено 0-го и 1-го порядков).

Собран в виде отдельного модуля на FastAPI: данные и результаты отдаются в JSON, чтобы их можно было использовать с фронтенда или из других сервисов в общем `docker-compose.yml`.

## Из чего состоит

Из одного `Dockerfile` собирается образ `neuro-fuzzy-api:local`, который запускается в трёх контейнерах:

- `neuro-fuzzy-migrate` — прогоняет миграции Alembic при старте и завершается
- `neuro-fuzzy-api` — сам HTTP API на порту `8000`
- `neuro-fuzzy-worker` — фоновый воркер, который забирает задачи обучения из NATS и обучает модель

В полном режиме (`INFRA_ENABLED=true`) используются PostgreSQL 16 (метаданные и результаты), MinIO (файлы датасетов и веса `.npz`), Redis 7 (кэш и отмена задач), NATS 2 JetStream (очередь обучения) и Keycloak 26 (JWT-авторизация).

## Запуск через Docker Compose

1. Скопировать шаблон переменных и вписать пароли:
```powershell
copy .env.example .env
```
   Нужно заполнить `POSTGRES_PASSWORD`, `MINIO_ROOT_PASSWORD`, `KEYCLOAK_ADMIN_PASSWORD`.

2. Собрать и поднять контейнеры:
```powershell
docker compose up --build -d
```

3. Проверить, что API поднялся:
```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/health/ready
```
   Документация Swagger открывается на `http://localhost:8000/docs` (схема — `/openapi.json`).

4. Если нужно сразу проверить весь стек (Keycloak, роли, загрузку, обучение TS-1 через воркер и графики):
```powershell
python scripts/smoke_test_docker.py --visualize
```

Остановить всё:
```powershell
docker compose down
```

## Подключение в общий `docker-compose.yml`

Файл `docker-compose.yml` в этом репозитории поднимает всё целиком для автономной проверки. Если Postgres, MinIO, Redis, NATS и Keycloak уже есть в общей системе, в общий `docker-compose.yml` достаточно перенести только три сервиса модуля и подключить их к общей сети.

Пример блока для общего compose:

```yaml
services:
  neuro-fuzzy-migrate:
    image: neuro-fuzzy-api:local
    build:
      context: ./services/neuro-fuzzy
      dockerfile: Dockerfile
    command: ["alembic", "upgrade", "head"]
    environment:
      DB_URL: "postgresql+asyncpg://${NF_DB_USER}:${NF_DB_PASSWORD}@${SYS_POSTGRES_HOST:-postgres}:5432/${NF_DB_NAME:-neuro_fuzzy}"
    depends_on:
      postgres:
        condition: service_healthy
    networks:
      - platform_net
    restart: on-failure

  neuro-fuzzy-api:
    image: neuro-fuzzy-api:local
    command: ["uvicorn", "app.neuro_fuzzy_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
    ports:
      - "${NF_API_PORT:-8000}:8000"
    environment: &nf_env
      INFRA_ENABLED: "true"
      DB_URL: "postgresql://${NF_DB_USER}:${NF_DB_PASSWORD}@${SYS_POSTGRES_HOST:-postgres}:5432/${NF_DB_NAME:-neuro_fuzzy}"
      MINIO_ENDPOINT: "${SYS_MINIO_ENDPOINT:-minio:9000}"
      MINIO_ACCESS_KEY: "${SYS_MINIO_ACCESS_KEY}"
      MINIO_SECRET_KEY: "${SYS_MINIO_SECRET_KEY}"
      MINIO_BUCKET_DATASETS: "${NF_BUCKET_DATASETS:-datasets}"
      MINIO_BUCKET_MODELS: "${NF_BUCKET_MODELS:-trained-models}"
      REDIS_URL: "${SYS_REDIS_URL:-redis://redis:6379/0}"
      NATS_URL: "${SYS_NATS_URL:-nats://nats:4222}"
      NEURO_FUZZY_DATA_DIR: "/app/.data/neuro_fuzzy"
      WORKER_CONCURRENCY: "${NF_WORKER_CONCURRENCY:-2}"
      WORKER_MAX_ATTEMPTS: "5"
      AUTH_ENABLED: "true"
      AUTH_PROVIDER: "keycloak"
      KEYCLOAK_ISSUER: "${SYS_KEYCLOAK_ISSUER}"
      KEYCLOAK_JWKS_URL: "${SYS_KEYCLOAK_JWKS_URL}"
      KEYCLOAK_AUDIENCE: "${NF_KEYCLOAK_AUDIENCE:-neuro-fuzzy-api}"
      NEURO_FUZZY_CORS_ORIGINS: "${SYS_FRONTEND_ORIGINS:-*}"
      LOG_LEVEL: "INFO"
    volumes:
      - neuro_fuzzy_data:/app/.data/neuro_fuzzy
    depends_on:
      neuro-fuzzy-migrate:
        condition: service_completed_successfully
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4)"]
      interval: 15s
      timeout: 5s
      retries: 5
      start_period: 45s
    networks:
      - platform_net
    restart: unless-stopped

  neuro-fuzzy-worker:
    image: neuro-fuzzy-api:local
    command: ["python", "-m", "app.neuro_fuzzy_service.worker"]
    environment: *nf_env
    volumes:
      - neuro_fuzzy_data:/app/.data/neuro_fuzzy
    depends_on:
      neuro-fuzzy-migrate:
        condition: service_completed_successfully
    healthcheck:
      disable: true
    networks:
      - platform_net
    restart: unless-stopped
```

Внутри общей Docker-сети к сервису можно обращаться по адресу `http://neuro-fuzzy-api:8000` (снаружи — `http://localhost:8000`).

Основные настройки через env:
- `INFRA_ENABLED` — `true` для работы с Postgres/MinIO/Redis/NATS, `false` для локального режима
- `DB_URL` — адрес Postgres (`postgresql+asyncpg://...` для миграций, `postgresql://...` для API и воркера)
- `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY` — доступ к MinIO
- `REDIS_URL`, `NATS_URL` — адреса Redis и NATS
- `AUTH_ENABLED`, `KEYCLOAK_ISSUER`, `KEYCLOAK_JWKS_URL`, `KEYCLOAK_AUDIENCE` — проверка JWT через Keycloak
- `NEURO_FUZZY_CORS_ORIGINS` — разрешённые адреса фронтенда (по умолчанию `*`)

## Примеры работы с API

В тестовом реалме Keycloak (`keycloak/realm-neuro-fuzzy.json`) созданы два пользователя:
- `demo` / `demo-change-me` (роль `user`)
- `admin` / `admin-change-me` (роли `user`, `admin`)

Все датасеты и задачи привязаны к `sub` из токена, чужие данные не видны (`404`). Если `AUTH_ENABLED=false`, пользователя можно передавать заголовком `X-User-ID`.

### 1. Получить токен

```powershell
$token = (Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8081/realms/neuro-fuzzy/protocol/openid-connect/token" `
  -Body @{
    grant_type = "password"
    client_id  = "neuro-fuzzy-cli"
    username   = "demo"
    password   = "demo-change-me"
  }).access_token
```

### 2. Загрузить датасет

```bash
curl -X POST "http://localhost:8000/api/v1/datasets/upload" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@data.csv;type=text/csv"
```

В ответ вернётся `dataset_id`, список колонок и число строк.

### 3. Запустить обучение ANFIS

`POST /api/v1/networks/train`:
```json
{
  "dataset_id": "6e874139-66c9-4976-9051-bdd4253e45fa",
  "feature_columns": ["x1", "x2"],
  "target_columns": ["y"],
  "epochs": 100,
  "learning_rate": 0.03,
  "nodes_per_input": 2,
  "sugeno_order": 1,
  "train_fraction": 0.70,
  "validation_fraction": 0.15,
  "test_fraction": 0.15,
  "random_state": 17
}
```

- `sugeno_order: 0` — Такаги–Сугено 0-го порядка (по умолчанию)
- `sugeno_order: 1` — Такаги–Сугено 1-го порядка (линейные последствия, гибридное обучение с МНК)
- Есть ограничение на число правил (`nodes_per_input ** len(feature_columns) <= 1024`), чтобы воркер не упёрся в память.

### 4. Забрать результаты, правила и сделать прогноз

- `GET /api/v1/tasks/{task_id}` — статус (`pending`, `training`, `completed`, `cancelled`, `failed`) и текущая эпоха
- `POST /api/v1/tasks/{task_id}/cancel` — отмена задачи
- `GET /api/v1/tasks/{task_id}/results` — метрики (`mse`, `rmse`, `mae`, `r2`), разбиение выборки, история ошибок `history` и тестовые пары `test_predictions` (для графиков)
- `GET /api/v1/tasks/{task_id}/rules` — нечёткие правила и параметры `scaler`
- `GET /api/v1/tasks/{task_id}/model` — скачать файл модели `.npz`
- `POST /api/v1/tasks/{task_id}/predict` — прогноз на новых сырых данных (нормализация применяется автоматически):
```json
{
  "rows": [[2.5, 3.0], [4.0, 2.2]]
}
```

### 5. Остальные эндпоинты

- Датасеты: `POST /api/v1/datasets/from-url`, `GET /api/v1/datasets`, `GET/PATCH/DELETE /api/v1/datasets/{id}`, `GET /api/v1/datasets/{id}/download?format=csv|xlsx`
- Предобработка (`/api/v1/datasets/{id}/processing/`): `remove-columns`, `remove-rows`, `cell` (`PATCH`), `missing` (`GET`), `drop-missing`, `fill-mean`, `scale` (`standard`, `minmax`, `robust`, `maxabs`), `encode`, `one-hot`
- Корреляция и классические модели: `POST /api/v1/analysis/correlation`, `POST /api/v1/analysis/models`, `POST /api/v1/analysis/predict` (доступны `linear_regression`, `ridge`, `lasso`, `svm`, `svc`, `knn`, `knn_classifier`, `decision_tree`, `random_forest`, `logistic_regression`)
- Служебные: `GET /api/v1/auth/me`, `GET /api/v1/admin/diagnostics` (только для роли `admin`)

## Графики и таблицы

Сам сервис картинки не рисует, а отдаёт данные в JSON. Для построения графиков по завершённой задаче есть отдельный скрипт `scripts/visualize_task.py`:

```powershell
python scripts/visualize_task.py --task-id <TASK_UUID> --username demo --password demo-change-me
```

Можно также передать `--token <JWT>`, `--user-id <ID>` (для локального режима) или локальные JSON-файлы через `--results-file` и `--rules-file`.

В `artifacts/plots/<task_id>/` сохраняются:
- `learning_curve.png` — кривые ошибки train/validation по эпохам
- `actual_vs_predicted.png` — факт против прогноза на тесте
- `membership_functions.png` — гауссовы функции принадлежности по признакам
- `metrics.csv` и `summary.md` — метрики и список правил

## Локальный запуск и тесты (без Docker)

Для запуска и тестов без контейнеров используются `INFRA_ENABLED=false` и `AUTH_ENABLED=false` (файлы складываются локально в `.data/neuro_fuzzy`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest -q
```

Запуск API локально:
```powershell
$env:INFRA_ENABLED="false"
$env:AUTH_ENABLED="false"
uvicorn app.neuro_fuzzy_service.main:app --reload
```

Что планируется делать дальше — в [ROADMAP.md](ROADMAP.md).