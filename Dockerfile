FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    NEURO_FUZZY_DATA_DIR=/app/.data/neuro_fuzzy

WORKDIR /app

COPY requirements-api.txt ./requirements-api.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt

# Alembic files are required by the one-shot migration container as well as
# the API/Worker image. Keeping one image avoids version drift between services.
COPY app ./app
COPY migrations ./migrations
COPY alembic.ini ./alembic.ini

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/.data/neuro_fuzzy \
    && chown -R appuser:appuser /app/.data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.neuro_fuzzy_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
