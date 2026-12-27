# Neuro-Fuzzy Service (ANFIS API & Worker)

Микросервис для загрузки и предобработки табличных данных, базового статистического/ML-анализа и асинхронного обучения нейро-нечётких сетей архитектуры ANFIS (вывод Такаги–Сугено 0-го и 1-го порядков).

Сервис спроектирован как самостоятельный компонент более крупной системы: он принимает и отдаёт структурированные JSON-данные (включая историю обучения, тестовые предсказания и параметры правил для визуализации на стороне фронтенда или внешних сервисов) и предназначен для запуска в общем `docker-compose.yml` платформы.

---

## Состав модуля

Модуль собирается в один Docker-образ (`Dockerfile`, тег по умолчанию `neuro-fuzzy-api:local`) и запускается в виде трёх контейнеров:

| Контейнер | Команда запуска | Назначение |
| :--- | :--- | :--- |
| `neuro-fuzzy-migrate` | `alembic upgrade head` | Однократное применение миграций БД перед стартом сервиса |
| `neuro-fuzzy-api` | `uvicorn app.neuro_fuzzy_service.main:app --host 0.0.0.0 --port 8000` | HTTP API (FastAPI), аутентификация JWT, постановка задач в очередь |
| `neuro-fuzzy-worker` | `python -m app.neuro_fuzzy_service.worker` | Фоновый воркер NATS JetStream, выполняющий обучение ANFIS и сохранение артефактов |

**Зависимости инфраструктурного режима (`INFRA_ENABLED=true`):**
* **PostgreSQL 16** — метаданные датасетов, статусы задач, результаты и классические модели;
* **MinIO** — объектное хранилище исходных файлов (`.csv`, `.xlsx`) и обученных весов (`.npz`);
* **Redis 7** — кэш и координация отмены задач;
* **NATS 2 (JetStream)** — очередь задач обучения (`NF_TRAINING`) и публикация событий прогресса;
* **Keycloak 26** — выдача и проверка JWT-токенов (OIDC / RBAC).

---

## Быстрый старт (автономный запуск через Docker Compose)

Требуются Docker Desktop / Docker Engine с плагином `docker compose`.

1. Создайте `.env` из шаблона и задайте пароли:
```powershell
copy .env.example .env
```
   Обязательные переменные: `POSTGRES_PASSWORD`, `MINIO_ROOT_PASSWORD`, `KEYCLOAK_ADMIN_PASSWORD`.

2. Соберите образ и запустите стек:
```powershell
docker compose up --build -d
```

3. Проверьте готовность сервиса и зависимостей:
```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/health/ready
```
   Swagger UI доступен по адресу `http://localhost:8000/docs`, схема OpenAPI — `http://localhost:8000/openapi.json`.

4. (Опционально) Запустите сквозную проверку живого стека (Keycloak, RBAC, изоляция данных, обучение TS-1 через NATS/Worker и генерация графиков):
```powershell
python scripts/smoke_test_docker.py --visualize
```

Для остановки стека:
```powershell
docker compose down
```

---

## Встраивание в общий `docker-compose.yml` системы

Входящий в репозиторий `docker-compose.yml` поднимает полный автономный стенд вместе с PostgreSQL, MinIO, Redis, NATS и Keycloak. При интеграции модуля в общую систему, где эти сервисы уже развёрнуты централизованно, в общий `docker-compose.yml` добавляются **только 3 сервиса модуля** (`neuro-fuzzy-migrate`, `neuro-fuzzy-api`, `neuro-fuzzy-worker`), подключённые к общей Docker-сети системы.

### Пример фрагмента для общего `docker-compose.yml`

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
    # При наличии общего API Gateway проброс ports на хост можно убрать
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

volumes:
  neuro_fuzzy_data:

networks:
  platform_net:
    driver: bridge
```

### Основные переменные окружения

| Переменная | Обязательна | Описание |
| :--- | :---: | :--- |
| `INFRA_ENABLED` | да | `true` — работа с PostgreSQL/MinIO/Redis/NATS; `false` — локальный режим без внешней инфраструктуры |
| `DB_URL` | при `INFRA_ENABLED=true` | Строка подключения PostgreSQL (`postgresql://...` для API/Worker, `postgresql+asyncpg://...` для `migrate`) |
| `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY` | при `INFRA_ENABLED=true` | Адрес и ключи доступа к MinIO |
| `REDIS_URL`, `NATS_URL` | при `INFRA_ENABLED=true` | Адреса Redis и NATS JetStream |
| `AUTH_ENABLED`, `AUTH_PROVIDER` | нет | Включение проверки JWT (`true` / `keycloak`) |
| `KEYCLOAK_ISSUER`, `KEYCLOAK_JWKS_URL`, `KEYCLOAK_AUDIENCE` | при `AUTH_ENABLED=true` | Публичный `iss` токена, внутрисетевой URL ключей JWKS и целевая аудитория (`aud`) |
| `NEURO_FUZZY_CORS_ORIGINS` | нет | Разрешённые домены фронтенда через запятую (по умолчанию `*`) |
| `WORKER_CONCURRENCY` | нет | Число одновременных задач обучения на один экземпляр воркера (по умолчанию `2`) |

### Подключение из других сервисов системы

* **Внутри общей Docker-сети:** `http://neuro-fuzzy-api:8000`
* **Через проброшенный порт на хосте:** `http://localhost:8000`
* **Аутентификация:** заголовок `Authorization: Bearer <access_token>`, где токен выдан общим Keycloak (роли `user` и `admin`). При локальном запуске без Keycloak (`AUTH_ENABLED=false`) владелец данных передаётся заголовком `X-User-ID`.
* **Изоляция данных:** все датасеты и задачи привязаны к `sub` (идентификатору пользователя из JWT) — доступ к чужим ресурсам возвращает `HTTP 404`.
* **Спецификация контракта:** `GET /openapi.json` (для автогенерации клиентов на фронтенде и в смежных сервисах).

---

## Как вызывать API (примеры)

### 1. Получение токена (Keycloak)

В автономном стенде импортирован реалм `neuro-fuzzy` (`keycloak/realm-neuro-fuzzy.json`) с двумя тестовыми учётными записями:
* `demo` / `demo-change-me` (роль `user`)
* `admin` / `admin-change-me` (роли `user`, `admin`)

```powershell
$token = (Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8081/realms/neuro-fuzzy/protocol/openid-connect/token" `
  -Body @{
    grant_type = "password"
    client_id  = "neuro-fuzzy-cli"
    username   = "demo"
    password   = "demo-change-me"
  }).access_token

$headers = @{ Authorization = "Bearer $token" }
```

### 2. Загрузка датасета (`POST /api/v1/datasets/upload`)

```bash
curl -X POST "http://localhost:8000/api/v1/datasets/upload" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@data.csv;type=text/csv"
```

Ответ (`201 Created`):
```json
{
  "dataset_id": "6e874139-66c9-4976-9051-bdd4253e45fa",
  "filename": "data.csv",
  "size_bytes": 2418,
  "columns": ["x1", "x2", "y"],
  "rows": 120
}
```

### 3. Предобработка и корреляционный анализ

Доступно 9 операций предобработки под префиксом `/api/v1/datasets/{dataset_id}/processing/`: `remove-columns`, `remove-rows`, `cell` (`PATCH`), `missing` (`GET`), `drop-missing`, `fill-mean`, `scale` (`standard`, `minmax`, `robust`, `maxabs`), `encode` и `one-hot`.

Пример вычисления корреляционной матрицы (`POST /api/v1/analysis/correlation`):
```json
{
  "dataset_id": "6e874139-66c9-4976-9051-bdd4253e45fa",
  "columns": ["x1", "x2", "y"],
  "method": "pearson"
}
```

### 4. Запуск обучения ANFIS (`POST /api/v1/networks/train`)

Параметр `sugeno_order` задаёт порядок вывода Такаги–Сугено:
* `0` — константные последствия правил (по умолчанию);
* `1` — линейные последствия правил с гибридным обучением (регуляризованный МНК + градиентный шаг для функций принадлежности).

Максимальное число правил (`nodes_per_input ** len(feature_columns)`) ограничено `1024` для защиты воркера от переполнения памяти.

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

Ответ (`202 Accepted`):
```json
{
  "task_id": "bef819da-eb22-479a-bf5f-f17164946e3b",
  "dataset_id": "6e874139-66c9-4976-9051-bdd4253e45fa",
  "status": "pending"
}
```

### 5. Проверка статуса, метрик, правил и прогнозирование

* `GET /api/v1/tasks/{task_id}` — текущий статус (`pending` / `training` / `completed` / `cancelled` / `failed`) и прогресс по эпохам.
* `POST /api/v1/tasks/{task_id}/cancel` — отмена выполняющейся задачи.
* `GET /api/v1/tasks/{task_id}/results` — метрики (`mse`, `rmse`, `mae`, `r2`), разбиение выборки, а также готовые массивы для графиков:
  * `history`: `{ "epochs": [...], "train_loss": [...], "val_loss": [...] }`
  * `test_predictions`: `{ "y_true": [[...]], "y_pred": [[...]] }`
* `GET /api/v1/tasks/{task_id}/rules` — извлечённая база нечётких правил (`antecedents`, `consequent`, `rule_text`) и параметры нормализатора `scaler`.
* `GET /api/v1/tasks/{task_id}/model` — скачивание весов обученной сети (`.npz`).
* `POST /api/v1/tasks/{task_id}/predict` — прогноз на новых сырых данных (масштабирование сохранённым `StandardScaler` применяется автоматически):
```json
{
  "rows": [[2.5, 3.0], [4.0, 2.2]]
}
```

### 6. Классические модели для сравнения

* `POST /api/v1/analysis/models` — обучение классических моделей (`linear_regression`, `ridge`, `lasso`, `svm`, `svc`, `knn`, `knn_classifier`, `decision_tree`, `random_forest`, `logistic_regression`).
* `POST /api/v1/analysis/predict` — применение сохранённой классической модели.

### Сводная таблица эндпоинтов

| Метод и путь | Назначение |
| :--- | :--- |
| `GET /health`, `GET /health/ready` | Проверки liveness и readiness (PostgreSQL, MinIO, Redis, NATS) |
| `GET /api/v1/auth/me` | Информация о текущем пользователе и ролях |
| `GET /api/v1/admin/diagnostics` | Диагностика инфраструктуры (требуется роль `admin`) |
| `POST /api/v1/datasets/upload`, `POST /api/v1/datasets/from-url` | Загрузка датасета из файла или по публичному URL |
| `GET /api/v1/datasets`, `GET/PATCH/DELETE /api/v1/datasets/{id}` | Список, предпросмотр, переименование и удаление датасетов |
| `GET /api/v1/datasets/{id}/download?format=csv\|xlsx` | Экспорт датасета |
| `POST/PATCH/GET /api/v1/datasets/{id}/processing/*` | 9 операций предобработки (`remove-columns`, `remove-rows`, `cell`, `missing`, `drop-missing`, `fill-mean`, `scale`, `encode`, `one-hot`) |
| `POST /api/v1/analysis/correlation`, `POST /api/v1/analytic/models`, `POST /api/v1/analysis/predict` | Корреляция и классический анализ |
| `POST /api/v1/networks/train` | Постановка задачи обучения ANFIS |
| `GET /api/v1/tasks/{id}`, `/results`, `/rules`, `/model`, `/predict`, `/cancel` | Управление задачей ANFIS и получение результатов |

---

## Визуализация результатов

Сервис возвращает структурированные JSON-данные и намеренно не генерирует изображения внутри контейнера, чтобы не утяжелять образ и не смешивать вычисления с представлением. Для построения графиков и таблиц по ответам API предусмотрен отдельный скрипт `scripts/visualize_task.py`:

```powershell
python scripts/visualize_task.py --task-id <TASK_UUID> --username demo --password demo-change-me
```

Также поддерживается передача готового токена (`--token <JWT>`), локальный режим (`--user-id <ID>`) и офлайн-режим по сохранённым JSON-файлам (`--results-file`, `--rules-file`).

В папку `artifacts/plots/<task_id>/` сохраняются:
* `learning_curve.png` — график `Train MSE` и `Validation MSE` по эпохам с отметкой `best_epoch`;
* `actual_vs_predicted.png` — диаграмма рассеяния «факт vs прогноз» на тестовой выборке;
* `membership_functions.png` — обученные гауссовы функции принадлежности по каждому признаку (в исходных единицах);
* `metrics.csv` и `summary.md` — сводные таблицы параметров, метрик и извлечённых правил.

---

## Локальная разработка и тестирование (без Docker)

В локальном режиме используется `INFRA_ENABLED=false` и `AUTH_ENABLED=false` (файловое хранилище в `.data/neuro_fuzzy` и фоновое обучение в процессе API).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

Запуск автотестов (191 тест: ядро ANFIS TS-0/TS-1, API, предобработка, классический анализ, аутентификация, конфигурации Docker/Keycloak, визуализация):
```powershell
pytest -q
```

Локальный запуск API без внешних контейнеров:
```powershell
$env:INFRA_ENABLED="false"
$env:AUTH_ENABLED="false"
uvicorn app.neuro_fuzzy_service.main:app --reload
```

---

## План дальнейших работ

Список следующих задач по доработке, тестированию и интеграции в общую систему вынесен в [ROADMAP.md](ROADMAP.md).